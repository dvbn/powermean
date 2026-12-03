"""The keywords of the public calls: their collectors, validation and normalization.

``DESIGN.md``, Section 4.1 (the table of the arguments of ``fit``, their values and
defaults) and 4.6; ``design/02_computation.md``, Sections 5.7 and 6;
``design/04_inference_and_effects.md``, Sections 2 and 3; ``design/11_engineering.md``,
Section 5, rules 6 (no ``**kwargs`` between layers), 7 (options are data) and 13;
decisions D41, D45, D47 and D51; task M0.22.

The collectors.  A public call takes its formula and its data as its two named
parameters, positionally or by keyword (``data=df`` as ``DESIGN.md``, Section 4.1,
writes the call), and every other argument as a named keyword of a closed
``TypedDict`` (:class:`FitOptions`,
:class:`PrepareOptions`, :class:`PreparedFitOptions`), so that the formal signature
stays within the limits of the engineering rules while each approved keyword is
declared with its type and documented here.  The collector is a normalization
boundary at the entry point, not an options bag: :func:`collect` reads the keywords
given, refuses a key that no collector declares (``specification.unknown_option``,
listing the valid keywords), refuses the explicit request of a feature of a later
milestone (``specification.unimplemented``, naming the milestone; decision D41) and
hands explicit typed records to the preparation and the dispatch.  Nothing is
forwarded loosely between layers, no keyword has an ``Any`` type, and the run-time
``inspect.signature`` of a public function shows the collector, not its keys.

Omitted and explicit values.  A keyword that is omitted is omitted: it is told apart
from one given with the same value.  So the default working variance, ``tau = 1``,
does not conflict with an explicit ``variance=pm.NB2(kappa)``; the fixed values of a
convenience wrapper (``ppml``: ``omega = 1``, ``tau = 1``; ``gpml``: ``tau = 2``;
``logols``: ``omega = 0``) refuse a contradictory explicit value and accept an equal
one (``specification.conflicting``); the aliases ``cluster`` and ``vcov`` must agree;
and a later feature that is omitted is not activated and does not invalidate an
ordinary call, while its explicit inactive value (``cancel=None``,
``difference=False``, ``bias_correction=False``, ``moment="multiplicative"``,
``bread="observed"``, ``solver="newton"``) is accepted as the request of nothing
beyond the first milestone.  No advisor is instantiated.

Named HC methods (``plan/evidence/M1_contract.txt``, Sections 3.1, 3.2 and 6(a), (e);
decisions D55, D57, D60 and D65).  Without fixed effects, ``vcov`` also takes the exact
strings ``"HC0"`` to ``"HC5"`` and ``"HC4m"``, never beside a cluster; ``ssc`` and
``bread`` are then the per-request keywords of that method, validated by their domains
(a preset name or a custom record; ``"observed"`` or ``"expected"``; an explicit
``None`` refused) and recorded with the request
(:class:`~powermean.data.specs.Inference`).  Beside the robust covariance, given or
by default, and beside a one-way or multiway cluster request, ``ssc`` and ``bread``
are likewise the per-request keywords of that request, ``bread`` taking
``"observed"`` or ``"expected"``.  A ``vcov`` or ``cluster`` given to a fit replaces
the prepared request whole; ``ssc`` or ``bread`` given alone apply to the prepared
named method, robust or cluster request.

The robust covariance (contract, Sections 3.1 and 6(e); decisions D60 and D65).  The
keyword ``ssc`` beside ``vcov="robust"``, beside neither ``vcov`` nor ``cluster`` (the
robust default), or given alone to a fit of a prepared robust request, is that
request's explicit convention, validated by its domain (a preset name or a custom
record; an explicit ``None`` refused) and recorded with the typed request, whose robust
factor applies once and whose reference is the convention's.  An explicit ``"stata"``
is recorded as explicit too, its factor unchanged.  Omitted, the robust request keeps
the record, the provider and the covariance of the first milestone.

Cluster and multiway requests (``design/04_inference_and_effects.md``, Sections 2, 3
and 5; contract, Sections 3.1, 3.3 and 6(d), (e); decisions D4, D60 and D65).  The
key ``"cluster"`` of a ``vcov`` mapping, and its shorthand ``cluster``, name one
variable, ``a^b`` the interaction of two, or several dimensions joined by ``+``, as
``{"cluster": "a + b"}``, in their order, repetitions kept and no number of dimensions
fixed; beside it, ``"multiway"`` (``"cgm"``, the signed form and the default of two or
more dimensions, or ``"ddg"``) and ``"psd"`` (decision D4's ``"cgm"``, ``fixest``'s
rule ``"fixest"`` or ``"none"``, valid on a signed multiway request only) are the other
keys of the mapping, each
validated by the canonical :class:`~powermean.data.inference_requests.ClusterRequest`;
``"ssc"`` is no key of it (Section 6(e): an unknown key, whose valid keys are listed)
and ``"adjustment"`` stays a feature of a later milestone.  The keyword ``ssc`` beside
a cluster request, or given alone to a fit of a prepared cluster request, is that
request's explicit convention, validated by its domain (an explicit ``None`` refused)
and recorded with the typed request.  A single cluster variable with neither
``"multiway"`` nor ``"psd"`` and with ``ssc`` omitted keeps the record, the preparation
and the covariance of the first milestone; every other cluster request is typed,
including an explicit ``"stata"`` whose requested-convention provenance is kept.

The tolerance.  ``tol`` is a shorthand for the option ``tol`` of the certificate
(``DESIGN.md``, Section 4.1), and the one canonical table of defaults and domains is
:class:`~powermean.solve.options.SolverOptions`.  :func:`resolve_solver_options`
applies it: neither given, the canonical default; only one given, that value, validated
by the canonical domain; both given, each validated by the domain first (a Boolean does
not pass as a number) and then compared exactly, never approximately: equal values are
one value, unequal values are refused with ``specification.conflicting`` and no
precedence.  The presence of ``tol`` in a mapping is read before the defaults are
filled, so that an absent nested ``tol`` never conflicts with a top-level one, and a
:class:`~powermean.solve.options.SolverOptions` given as ``solver_options`` is a
complete resolved snapshot whose ``tol`` is a supplied value, equal to the default or
not: nothing infers an omission from a value.  Unknown keys of the mapping keep the
diagnostic of :func:`~powermean.solve.options.resolve_options`.  Presence is read on
the keywords as given: a ``tol`` keyword that is present is a supplied value whatever
it holds, so ``tol=None`` is validated like any other value and refused by the
canonical domain (``specification.invalid_value``), before any comparison; only the
absence of the keyword is the omission that takes the canonical default.  This rule
is the tolerance's, whose shorthand the design names; it is not a rule for every
nullable keyword.  A snapshot record is validated again against the canonical table
at this boundary (:func:`resolve_solver_options`): every value it holds is resolved
by the domain of its option, as a mapping's values are, so that a record whose
stored state was formed without the record's own validation (a reconstruction
that bypassed the constructor, as a deserialization can) reaches no solve with a
value outside its domain; a record that lacks a field is refused as not a snapshot.
A valid record resolves to an equal record.

What is normalized.  :class:`Specification` holds the typed records of one fit: the
:class:`~powermean.data.specs.Estimator` (any finite real order; a power variance
with ``tau`` in ``[1, 2]``, or any finite ``tau`` for the no-FE Newton fit at a
nonzero order, whose root outside ``[1, 2]`` is the selected root of
:mod:`powermean.solve.joint_root`, and for the private joint FE preview at a nonzero
order, the selected root of :mod:`powermean.solve.absorbed_root`, whose root-Newton
options are the existing nested ``root_options`` record of its ``solver_options``;
or the NB2 variance), ``positive_only``, the
:class:`~powermean.data.specs.Inference` (``"robust"``, one cluster variable, ``a^b``
the interaction of two, a typed cluster request of one or more dimensions, or a named
HC method), the resolved :class:`~powermean.solve.options.
SolverOptions` (with, outside ``[1, 2]``, the resolved
:class:`~powermean.solve.cancelled_records.RootOptions` of the six root-Newton keys
of ``design/02``, Section 5.7, read flat from the same ``solver_options``), the start
on the reported scale as an owned array (one vector at any
order, the order zero included, where the accepted forward map is ``theta_j = d_j
beta_j`` and the least-squares solve records the start without reading it,
``design/02``, Section 6; the list of starts of the instrumental systems is a
feature of milestone M4), the behavior on failure and whether the influence record
is kept.  :class:`Preparation`
holds what the sample construction reads: the weights with their stated kind, the
offset or the exposure (a column or an expression), the requested cluster dimensions,
the subset condition and the outcome domain.  The milestones of the refusals are
those of ``DESIGN.md``, Section 13, and of decision D41.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, Required, TypedDict, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from powermean import messages
from powermean.data.inference_conventions import ConventionValues, RetainedColumns
from powermean.data.inference_requests import HC_METHODS, ClusterRequest, HCMethod
from powermean.data.request_values import OMITTED, Omitted, given
from powermean.data.specs import (
    Estimator,
    Inference,
    PowerMean,
    explicit_bread,
    explicit_ssc,
)
from powermean.data.weights import WEIGHT_KINDS, WeightKind
from powermean.errors import SpecificationError
from powermean.inference.bread import Bread as FEBread
from powermean.interface.fe_bias_options import BiasRequest, resolve_bias_correction
from powermean.interface.fe_options import (
    FEVcovRequest,
    ResolvedFESolverOptions,
    check_deferred_vcov,
    resolve_cancel,
    resolve_fe_solver,
    resolve_fe_solver_options,
    resolve_fe_variance,
    resolve_fe_vcov,
    resolve_retain,
)
from powermean.model.order_scale import _mean_order
from powermean.model.rows import _immutable
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance
from powermean.solve.cancelled_records import ROOT_DOMAINS, RootOptions
from powermean.solve.certificate import outside_convex
from powermean.solve.convergence import CERTIFICATIONS, Certification
from powermean.solve.iols.candidate import refuse_iols
from powermean.solve.iols.options import (
    IOLS_OPTION_NAMES,
    IolsOptions,
    options_to_kernel_control,
    resolve_iols_options,
)
from powermean.solve.options import (
    DOMAINS,
    OPTION_NAMES,
    SolverOptions,
    resolve_options,
)

OnFailure = Literal["raise", "return"]
ON_FAILURE: tuple[OnFailure, ...] = ("raise", "return")
Bread = Literal["observed"]
Convention = Literal["stata"]
Moment = Literal["multiplicative"]
Solver = Literal["newton", "iols"]
SOLVERS: tuple[Solver, ...] = ("newton", "iols")
VcovSpec = str | Mapping[str, object]
DEFAULT_OMEGA = 1.0
DEFAULT_TAU = 1.0
# The values of the later features that request nothing beyond the first milestone.
INACTIVE_CANCEL = None
INACTIVE_DIFFERENCE = False
INACTIVE_BIAS_CORRECTION = False
DEFAULT_MOMENT: Moment = "multiplicative"
DEFAULT_SSC: Convention = "stata"
DEFAULT_BREAD: Bread = "observed"
DEFAULT_SOLVER: Solver = "newton"
_CERT_KEYS: frozenset[str] = frozenset(
    {"tol", "tol_secondary", "coef_tol", "rcond_min"}
)


class LaterOptions(TypedDict, total=False):
    """The keywords of ``fit`` whose features arrive at a later milestone.

    Each is declared so that its explicit request is refused with its milestone
    (decision D41) rather than as an unknown keyword; omitted, none is active.

    Parameters
    ----------
    cancel : str or bool, optional
        The fixed-effect block to cancel (``DESIGN.md``, 4.1); milestone M2.  The
        inactive ``None`` is accepted.
    difference : bool, str or mapping, optional
        Two-way difference moments; milestone M3.  The inactive ``False`` is accepted.
    bias_correction : bool or str, optional
        ``False`` leaves the fit unchanged. Joint BBP uses ``bias_group``
        independently of the covariance request. With cancellation,
        ``True`` or ``"short_group"`` corrects at the cancelled-group sampling and
        ``"cell"`` at the cancelled groups, or at a declared one-way classification
        made of complete cancelled groups. Other covariance requests use the
        cancelled groups for the correction. Reported coefficients use the BBP
        shift and first-order covariance uses the admitted uncorrected root.
        ``"wz"`` selects the Weidner and Zylkin PPML correction.
    bias_group : str or None, optional
        The retained column of sampling groups for a joint BBP correction.
        Each class is a dependence clique for ``"cell"`` or an independent short
        history for ``"short_group"`` (also selected by ``True``). An ungrouped
        cell correction assumes conditional independence of individual rows.
        The covariance request is separate. For a prepared fit, retain the
        column using ``bias_group`` or ``retain`` during preparation.
    moment : str, optional
        The instrument moment type; ``"multiplicative"``, the moment of the first
        milestone, is accepted; ``"additive"`` arrives at milestone M4.
    gmm : str, optional
        The weighting of an overidentified system; milestone M4.
    advise : str or mapping, optional
        The advisory output; milestone M1.  No advisor runs at the first milestone.
    threads : int, optional
        The thread setting of BLAS and kernels; milestone M1.
    ssc : str or ConventionValues, optional
        The small-sample convention.  Beside a named HC method (``vcov="HC0"`` to
        ``"HC5"`` or ``"HC4m"``), the explicit convention of that request:
        ``"stata"``, ``"none"``, ``"regression"`` or a custom record, whose factor
        the method's own must equal by formula and exact counts, else it is refused
        as a second correction.  Beside a cluster request of one or more dimensions,
        the explicit convention of that request, whose cluster factor applies once,
        whose reference is the request's and whose ``"psd"`` treatment decides an
        indefinite signed multiway estimate unless the request's ``"psd"`` key does;
        never a key of the ``vcov`` mapping.  Beside the robust covariance, given or
        by default, the explicit convention of that request, whose robust factor
        applies once and whose reference is the convention's; omitted, the
        ``"stata"`` convention of the first milestone.
    bread : str, optional
        The bread of the covariance, ``"observed"`` (the default) or ``"expected"``.
        Without fixed effects, either is accepted beside the robust covariance, given
        or by default, a named HC method and a one-way or multiway cluster request.
        With fixed effects, ``"expected"`` is accepted on a joint fit and refused on
        cancelled, mixed and WZ-adjusted fits, which require ``"observed"``.
    """

    cancel: str | bool | None
    difference: bool | str | Mapping[str, object]
    bias_correction: bool | str
    bias_group: str | None
    moment: str
    gmm: str
    advise: str | Mapping[str, object]
    threads: int
    ssc: str | ConventionValues
    bread: str


class PrepareOptions(LaterOptions, total=False):
    """The keywords of ``prepare``: the sample, its domain and the default inference.

    Parameters
    ----------
    positive_only : bool, default False
        Whether the sample keeps the rows of positive outcome only: the outcome
        domain of every fit of the prepared problem (``design/01``, Section 3.2).
    weights : str, optional
        The column of the weights.
    weight_type : {"analytic", "frequency", "probability"}, default "analytic"
        The kind of the weights, as the caller states it; with ``weights`` only.
    offset : str, optional
        The offset on the log power-mean scale: a column of the data, or a
        Formulaic expression of its columns that evaluates to one numeric column.
        Not together with ``exposure``.
    exposure : str, optional
        The exposure, whose logarithm is the offset: a column or an expression,
        strictly positive.  Not together with ``offset``.
    subset : array_like of bool or pandas.Series, optional
        The evaluated subset condition, one Boolean per row of the data, as
        ``df["x"] > 0``; a missing condition excludes its row (``design/02``,
        Section 2, step 1).
    vcov : str or mapping, optional
        The default covariance of the fits: ``"robust"`` (the default),
        ``{"cluster": "a"}`` for one cluster variable, ``"a^b"`` the interaction of
        two, or, without fixed effects, several dimensions as ``{"cluster": "a + b"}``
        with the optional keys ``"multiway"`` (``"cgm"``, the default signed form,
        or ``"ddg"``) and ``"psd"`` (``"cgm"``, ``"fixest"`` or ``"none"``, on a
        signed multiway request only), with its ``ssc``; or a named HC method by its
        exact string,
        ``"HC0"``, ``"HC1"``, ``"HC2"``, ``"HC3"``, ``"HC4"``, ``"HC4m"`` or
        ``"HC5"``, with its ``ssc`` and ``bread``.  Every requested dimension is
        retained with the sample.  The key ``"adjustment"`` arrives at milestone M2,
        HAC and Conley at a later release.  ``"robust"`` takes its ``ssc`` too.
    cluster : str, optional
        A shorthand for ``vcov={"cluster": cluster}``, one or several dimensions;
        consistent with ``vcov``.
    """

    positive_only: bool
    weights: str
    weight_type: WeightKind
    offset: str
    exposure: str
    subset: Sequence[object] | ArrayLike | pd.Series[Any]
    vcov: VcovSpec
    cluster: str | Sequence[str]
    retain: str | Sequence[str] | None


@dataclass(frozen=True)
class GPPML:
    """Estimate the working variance from a single pilot mean fit.

    ``pilot_tau`` selects a power in ``[1, 2]`` and defaults to 1 (PPML at
    order one). Use ``family="power"`` for a power variance or
    ``family="nb2"`` for an NB2 working variance. Pass this request as
    ``variance`` to a Newton fit at a nonzero mean order.

    For ``family="nb2"``, a selected variance proportional to the squared
    mean uses the Gamma working variance. The G-PPML record reports its
    positive ``quadratic_scale``, zero linear ``scale``, and ``kappa=None``.

    The default standard errors measure sampling uncertainty in the estimated
    slopes while holding the fitted working variance function fixed. Set
    ``adjust_variance=True`` to propagate variance-estimation uncertainty,
    including same-sample cross terms, for eligible joint power and
    interior-NB2 fits. Power covariance uses a smooth approximation for the
    pilot derivative through the cast variance moments. The variance fit keeps
    its cast inputs and Stata stopping rule.
    The fixed-shape covariance suffices when the shape contribution vanishes
    at first order. The adjustment assumes common-zero held-pilot moments,
    strong identification, and centered scores on independent sampling units.
    It uses observed bread and the supplied one-way cluster covariance, with
    whole short histories within each declared cluster. An eligible opted-in
    joint fit without a cluster declaration reports its fixed-shape
    covariance and discloses the omitted variance-estimation uncertainty in
    the summary and covariance metadata.

    An adjusted result retains the matching fit-time covariance for
    ``result.with_vcov("fixed_shape")``. Its stored adjustment can be selected
    again with ``result.with_vcov("estimated_shape")``. See
    ``result.provenance.gppml`` for the inference used and any scope limitation.
    """

    family: Literal["power", "nb2"] = "power"
    pilot_tau: float = 1.0
    adjust_variance: bool = False

    def __post_init__(self) -> None:
        """Validate the family, the convex pilot power and the covariance switch."""
        if type(self.family) is not str or self.family not in ("power", "nb2"):
            raise _invalid("family", self.family, "'power' or 'nb2'")
        valid = "a finite power in [1, 2]"
        power = _finite_real(self.pilot_tau, "pilot_tau", valid)
        if not 1.0 <= power <= 2.0:
            raise _invalid("pilot_tau", self.pilot_tau, valid)
        if type(self.adjust_variance) is not bool:
            raise _invalid("adjust_variance", self.adjust_variance, "True or False")
        object.__setattr__(self, "pilot_tau", power)


class PreparedFitOptions(LaterOptions, total=False):
    """The keywords of ``Prepared.fit`` and the estimation keywords of ``fit``.

    Parameters
    ----------
    omega : float, default 1.0
        The mean order, any finite real; ``0`` is log OLS.
    tau : float, optional
        The index of the power working variance. The default is 1 for an
        ordinary or joint fit and 2 for a cancelled fit. Supply either
        ``tau`` or ``variance``. Outside ``[1, 2]`` the Newton solver at nonzero
        order seeks a selected local root within the formulation's domain.
    variance : NB2Variance, PowerVariance or GPPML, optional
        A working-variance object, for example ``pm.NB2(kappa=0.5)`` with any
        ``kappa >= 0``, or ``pm.GPPML()`` to estimate the variance from a pilot.
    positive_only : bool, optional
        The outcome domain, which the prepared problem fixed: an explicit value must
        equal it.
    vcov : str or mapping, optional
        The covariance of this fit, as in ``prepare``, whose certificate's
        coefficient gate reads its standard errors; every cluster dimension must have
        been retained by the preparation.  Given, it replaces the prepared request
        with its ``ssc`` and ``bread``.
    cluster : str, optional
        A shorthand for ``vcov={"cluster": cluster}``, one or several dimensions;
        consistent with ``vcov``.
    solver : {"newton", "iols"}, default "newton"
        IOLS is available for supported positive-order models without fixed
        effects. Order zero uses the dedicated linear solve.
    solver_options : mapping or SolverOptions, optional
        The options of the certificate and of the convex Newton solver
        (``design/02``, Section 5.7), as a mapping of names to values or as the
        typed record of ``solver_defaults``; unknown keys are refused with the valid
        ones.  A fit with ``tau`` outside ``[1, 2]`` also reads the root-Newton keys
        of Section 5.7 from the mapping: ``root_armijo``, ``root_max_backtracks``,
        ``root_max_iter``, ``merit_metric`` (``"gamma"`` or ``"gram"``),
        ``continuation`` (``"fallback"`` or ``"never"``) and ``continuation_step``,
        with their defaults where omitted; another fit refuses them as unknown.
    tol : float, optional
        The certificate tolerance: a shorthand for the option ``tol`` of
        ``solver_options`` (the module docstring).
    start : array_like, optional
        One starting coefficient vector on the reported scale, one finite value per
        coefficient of the design; mapped to the coordinates of the solver by the
        accepted range-safe forward map and recorded in both coordinates.  At
        ``omega = 0`` the map is ``theta_j = d_j beta_j``, and the least-squares
        solve records the start without reading it.  A list of starts belongs to
        the instrumental systems of milestone M4.
    on_failure : {"raise", "return"}, default "raise"
        What happens when no certified solution is obtained: ``ConvergenceError``
        with the last state, or a result flagged as not certified whose inference
        is withheld.
    keep_influence : bool, default True
        Whether the influence contributions are kept after the default covariance
        is formed (``design/04``, Section 1).
    sample_analysis : {"light", "exact"}, default "light"
        How the sample of a fit with zero outcomes is screened before the solve.
        ``"light"``: the sample closure and the light separation screens of
        Stata's ``ppmlhdfe`` (level count, simplex, ReLU) and a check of two-block
        fixed-effect bridges, which remove the rows they flag; one certificate on
        the final result.  ``"exact"``: the exact analyses (separation with its
        dual proof; at ``tau = 2`` the existence analysis after a solve that does
        not certify).  The same for every estimator.
    keep_singletons : bool, default False
        Whether rows alone in a level of a fixed-effect block are kept.  By
        default they are removed, with the sample closure, on every route with
        fixed effects (joint, cancelled, mixed), as Stata's ``keepsingletons``
        option leaves them out by default.
    certification : {"convergence", "full"}, default "convergence"
        ``"convergence"`` requires the solver's own rule and fresh re-evaluation
        of the original equations, including one unapplied Newton correction.
        Its original-row index RMS must meet the primary ``tol``; an unresolved
        correction fails the fit. Requested inference follows these checks. ``"full"``
        retains the existing full certificate and its certificate-driven retries.
        These policies can return different endpoints and work histories.
    """

    omega: float
    tau: float
    variance: NB2Variance | PowerVariance | GPPML
    positive_only: bool
    vcov: VcovSpec
    cluster: str | Sequence[str]
    solver: str
    solver_options: Mapping[str, object] | SolverOptions | IolsOptions
    tol: float
    start: ArrayLike
    on_failure: OnFailure
    keep_influence: bool
    sample_analysis: Literal["light", "exact"]
    keep_singletons: bool
    certification: Certification


class FitOptions(PrepareOptions, PreparedFitOptions, total=False):
    """The keywords of ``fit``, ``ppml``, ``gpml`` and ``logols``.

    The union of :class:`PrepareOptions` and :class:`PreparedFitOptions`: ``fit``
    prepares the sample once and fits it, so it takes every keyword of both.
    """


class DifferenceGMMOptions(TypedDict, total=False):
    """Keywords of the exogenous two-way difference estimators in ``fit``."""

    estimator: Required[Literal["gmm1", "gmm2"]]
    fe_layout: Literal["rectangular", "directed"]
    vcov: Literal["paper", "stata"]
    start: ArrayLike | None
    max_iter: int


# The milestone that each later feature arrives at (DESIGN.md, Section 13; D41).
LATER_FEATURES: frozenset[str] = frozenset(
    {
        "cancel",
        "difference",
        "bias_correction",
        "bias_group",
        "moment",
        "gmm",
        "advise",
        "threads",
        "ssc",
        "bread",
        "retain",
    }
)
FE_ACTIVE_FEATURES: frozenset[str] = frozenset(
    {"cancel", "ssc", "bread", "retain", "bias_correction", "bias_group"}
)
# The per-request keywords of a named HC method without fixed effects (6(e)).
NAMED_HC_FEATURES: frozenset[str] = frozenset({"ssc", "bread"})
# The per-request keywords of a cluster request without fixed effects (6(e)).
CLUSTER_FEATURES: frozenset[str] = frozenset({"ssc", "bread"})
# The per-request keywords of the robust covariance without fixed effects (3.1, 6(e)).
ROBUST_FEATURES: frozenset[str] = frozenset({"ssc", "bread"})
# The keys of a cluster mapping of ``vcov`` (6(d)); ``"ssc"`` is not one (6(e)).
CLUSTER_KEYS: tuple[str, ...] = ("cluster", "multiway", "psd")
VALID_VCOV = (
    "'robust', 'HC0', 'HC1', 'HC2', 'HC3', 'HC4', 'HC4m', 'HC5', or a mapping with "
    "'cluster'"
)
# The keywords of each collector, in the order of their declaration.
LATER_KEYWORDS: tuple[str, ...] = tuple(LaterOptions.__annotations__)
PREPARE_KEYWORDS: tuple[str, ...] = tuple(PrepareOptions.__annotations__)
PREPARED_FIT_KEYWORDS: tuple[str, ...] = tuple(PreparedFitOptions.__annotations__)
FIT_KEYWORDS: tuple[str, ...] = tuple(FitOptions.__annotations__)
# The keywords that describe the sample, which a prepared problem has fixed.
SAMPLE_KEYWORDS: tuple[str, ...] = ("weights", "weight_type", "offset", "exposure")
VARIANCES = "a working variance: NB2Variance (pm.NB2) or PowerVariance"
START = "one finite real value per coefficient of the design"
SNAPSHOTS = (
    "complete SolverOptions records, or mappings of solver option names to values"
)
# The marker of a field that a snapshot record does not hold.
_ABSENT = object()


def _unknown(kind: str, key: object, valid: Sequence[str]) -> SpecificationError:
    """The refusal of a keyword that a collector does not declare."""
    return SpecificationError(
        "specification.unknown_option",
        {"kind": kind, "key": key, "valid": messages.format_keys(valid)},
    )


def _invalid(argument: str, value: object, valid: str) -> SpecificationError:
    """The refusal of a value outside the domain of its argument."""
    return SpecificationError(
        "specification.invalid_value",
        {"argument": argument, "value": value, "valid": valid},
    )


def _conflicting(first: str, second: str) -> SpecificationError:
    """The refusal of two arguments that cannot be given together."""
    return SpecificationError(
        "specification.conflicting", {"first": first, "second": second}
    )


def _unimplemented(feature: str) -> SpecificationError:
    """The refusal of a feature that is not available in this version."""
    return SpecificationError(
        "specification.unimplemented",
        {"feature": feature},
    )


def requests_named_hc(
    options: Mapping[str, object], default: Inference | None = None
) -> bool:
    """Whether the covariance requested by a call is a named HC method.

    Read from the keywords as given, before they are collected: a ``vcov`` given is
    the exact string of a method; with neither ``vcov`` nor ``cluster``, the request
    is ``default``, the prepared problem's, where there is one.
    """
    vcov = options.get("vcov")
    if vcov is not None:
        return isinstance(vcov, str) and vcov in HC_METHODS
    if options.get("cluster") is not None:
        return False
    return default is not None and default.covariance == "hc"


def requests_cluster(
    options: Mapping[str, object], default: Inference | None = None
) -> bool:
    """Whether the covariance requested by a call is a cluster covariance.

    Read from the keywords as given, before they are collected: a ``vcov`` given is a
    mapping with the key ``"cluster"``; a ``cluster`` given is one; with neither, the
    request is ``default``, the prepared problem's, where there is one.  One or more
    dimensions alike: the call's ``ssc`` is then that request's convention.
    """
    vcov = options.get("vcov")
    if vcov is not None:
        return isinstance(vcov, Mapping) and "cluster" in vcov
    if options.get("cluster") is not None:
        return True
    return default is not None and default.covariance == "cluster"


def requests_robust(
    options: Mapping[str, object], default: Inference | None = None
) -> bool:
    """Whether the covariance requested by a call is the robust covariance.

    Read from the keywords as given, before they are collected: a ``vcov`` given is the
    exact string ``"robust"``; a ``cluster`` given is not; with neither, the request is
    ``default``, the prepared problem's, where there is one, else the robust default.
    The call's ``ssc`` is then that request's convention (contract, 3.1 and 6(e)).
    """
    vcov = options.get("vcov")
    if vcov is not None:
        return isinstance(vcov, str) and vcov == "robust"
    if options.get("cluster") is not None:
        return False
    return default is None or default.covariance == "robust"


def collect(
    options: Mapping[str, object],
    kind: str,
    valid: Sequence[str],
    *,
    has_fixed_effects: bool = False,
    named_hc: bool = False,
    clustered: bool = False,
    robust: bool = False,
) -> Mapping[str, object]:
    """The keywords given, checked against the keywords of a collector.

    Parameters
    ----------
    options : mapping
        The keywords as received, owned by the caller and read once.
    kind : str
        The name of the call in a refusal, as ``"keyword of fit"``.
    valid : sequence of str
        The keywords that the collector declares.
    has_fixed_effects : bool, default False
        Whether the formula has a fixed-effects part.
    named_hc : bool, default False
        Whether the call requests a named HC method (:func:`requests_named_hc`):
        its ``ssc`` and ``bread`` are then the keywords of that request, validated
        with it, and not later features.
    clustered : bool, default False
        Whether the call requests a cluster covariance (:func:`requests_cluster`):
        its ``ssc`` and ``bread`` are then the keywords of that request, validated
        with it, and not later features.
    robust : bool, default False
        Whether the call requests the robust covariance (:func:`requests_robust`):
        its ``ssc`` and ``bread`` are then the keywords of that request, validated
        with it, and not later features.

    Returns
    -------
    mapping
        A read-only copy of the keywords given, in their order.

    Raises
    ------
    SpecificationError
        ``specification.unknown_option`` for the first key, in the order given,
        that the collector does not declare; ``specification.unimplemented`` for
        the first explicit request of a later feature (:func:`later_feature`).
    """
    if not has_fixed_effects:
        valid = tuple(key for key in valid if key != "retain")
    for key in options:
        if key not in valid:
            raise _unknown(kind, key, valid)
    for key, value in options.items():
        if key in LATER_FEATURES:
            if options.get("solver") == "iols" and not has_fixed_effects:
                _iols_later_feature(key, value)
            if has_fixed_effects and key in FE_ACTIVE_FEATURES:
                continue
            if named_hc and key in NAMED_HC_FEATURES:
                continue
            if clustered and key in CLUSTER_FEATURES:
                continue
            if robust and key in ROBUST_FEATURES:
                continue
            later_feature(key, value)
    return MappingProxyType(dict(options))


def _iols_later_feature(key: str, value: object) -> None:
    """Preserve the accepted IOLS unsupported-feature capability boundary."""
    if key == "cancel" and not _same_value(value, INACTIVE_CANCEL):
        refuse_iols("cancelled fixed effects")
    if key == "difference" and not _same_value(value, INACTIVE_DIFFERENCE):
        refuse_iols("difference moments")
    if key == "bias_correction" and not _same_value(value, INACTIVE_BIAS_CORRECTION):
        refuse_iols("bias corrections")
    if key == "gmm" or (key == "moment" and not _same_value(value, DEFAULT_MOMENT)):
        refuse_iols("instruments (i2SLS)")


def later_feature(key: str, value: object) -> None:
    """Refuse the explicit request of a later feature; accept its inactive value.

    ``cancel=None``, ``difference=False``, ``bias_correction=False``,
    ``moment="multiplicative"``, ``ssc="stata"`` and ``bread="observed"`` request
    nothing beyond the first milestone; every other value, and any value of
    ``gmm``, ``advise`` and ``threads``, is refused with its milestone.
    """
    inactive: dict[str, object] = {
        "cancel": INACTIVE_CANCEL,
        "difference": INACTIVE_DIFFERENCE,
        "bias_correction": INACTIVE_BIAS_CORRECTION,
        "bias_group": None,
        "moment": DEFAULT_MOMENT,
        "ssc": DEFAULT_SSC,
        "bread": DEFAULT_BREAD,
        "retain": None,
    }
    if key in inactive and _same_value(value, inactive[key]):
        return
    raise _unimplemented(f"{key}={value!r}")


def _same_value(value: object, inactive: object) -> bool:
    """Whether ``value`` is the inactive value, by exact type and equality."""
    return type(value) is type(inactive) and bool(value == inactive)


# ------------------------------------------------------------------ the estimator


def _finite_real(value: object, argument: str, valid: str) -> float:
    """A finite real number other than a Boolean, as ``float``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise _invalid(argument, value, valid)
    number = float(value)
    if not np.isfinite(number):
        raise _invalid(argument, value, valid)
    return number


def resolve_omega(value: object) -> float:
    """The mean order: any finite real number, ``-0.0`` as ``0.0``."""
    return _mean_order(_finite_real(value, "omega", "finite real numbers"))


def _power_variance(
    tau: object, *, solver: Solver = "newton", omega: float = DEFAULT_OMEGA
) -> PowerVariance:
    """The power variance of ``tau``: any finite ``tau`` for the root route.

    Outside ``[1, 2]`` the Newton fit at a nonzero order is the joint root route;
    ``solver="iols"`` refuses it as before, and the order zero, whose least-squares
    route has no working variance to select a root of, keeps milestone M2.
    """
    valid = "finite real numbers"
    if solver == "iols":
        valid = "finite real numbers in [1, 2]"
    value = _finite_real(tau, "tau", valid)
    if not 1.0 <= value <= 2.0:
        if solver == "iols":
            refuse_iols(f"Power(tau={tau!r}) outside [1, 2]")
        if omega == 0.0:
            raise _unimplemented(f"tau={tau!r} outside [1, 2]")
    return PowerVariance(tau=value)


def _variance_object(
    variance: object, *, solver: Solver = "newton", omega: float = DEFAULT_OMEGA
) -> PowerVariance | NB2Variance:
    """A working-variance object of an accepted exact type, as given."""
    if type(variance) is NB2Variance:
        if solver == "iols":
            refuse_iols("NB2 working variance")
        return variance
    if type(variance) is PowerVariance:
        return _power_variance(variance.tau, solver=solver, omega=omega)
    raise _invalid("variance", variance, VARIANCES)


def resolve_variance(
    tau: object | None,
    variance: object | None,
    *,
    solver: Solver = "newton",
    omega: float = DEFAULT_OMEGA,
) -> PowerVariance | NB2Variance:
    """The working variance of ``tau`` or ``variance``, or the default of neither.

    Parameters
    ----------
    tau : object or None
        The explicit ``tau``, or ``None`` where omitted.
    variance : object or None
        The explicit ``variance``, or ``None`` where omitted.
    solver : {"newton", "iols"}, default "newton"
        The solver of the fit.
    omega : float, default 1.0
        The resolved mean order of the fit.

    Returns
    -------
    PowerVariance or NB2Variance
        ``PowerVariance(tau=1)`` where neither is given; the power variance of an
        explicit finite ``tau`` (outside ``[1, 2]`` for the Newton solver at a nonzero
        order only); the object given as ``variance``.

    Raises
    ------
    SpecificationError
        Both given (``specification.conflicting``); ``tau`` outside ``[1, 2]`` at
        ``omega = 0`` (``specification.unimplemented``, M2); a value that is not a
        finite real number or an object of another type
        (``specification.invalid_value``).
    SolverCapabilityError
        ``tau`` outside ``[1, 2]`` or NB2 with ``solver="iols"``.
    """
    if tau is not None and variance is not None:
        raise _conflicting(f"tau={tau!r}", f"variance={variance!r}")
    if variance is not None:
        return _variance_object(variance, solver=solver, omega=omega)
    if tau is not None:
        return _power_variance(tau, solver=solver, omega=omega)
    return PowerVariance(tau=DEFAULT_TAU)


def resolve_estimator(
    options: Mapping[str, object], *, solver: Solver = "newton"
) -> Estimator:
    """The estimator record of the keywords ``omega``, ``tau`` and ``variance``."""
    omega = resolve_omega(options.get("omega", DEFAULT_OMEGA))
    variance = resolve_variance(
        options.get("tau"), options.get("variance"), solver=solver, omega=omega
    )
    return Estimator(mean=PowerMean(omega), variance=variance)


# ------------------------------------------------------------------ the inference


def cluster_dimensions(value: object) -> tuple[str, ...]:
    """The cluster dimensions of the public spelling, in order (module docstring).

    One variable as given, ``a^b`` for an interaction of two, or several dimensions
    joined by ``+`` (``"a + b"``), each stripped and checked by the canonical
    :class:`~powermean.data.inference_requests.ClusterRequest`: nonempty names,
    repetitions kept, no number of dimensions fixed.
    """
    if not isinstance(value, str) or not value.strip():
        raise _invalid("vcov", {"cluster": value}, "the name of a cluster variable")
    if "+" not in value:
        return (value,)
    return ClusterRequest(tuple(part.strip() for part in value.split("+"))).dimensions


def cluster_inference(
    dimensions: tuple[str, ...],
    multiway: object = OMITTED,
    psd: object = OMITTED,
) -> Inference:
    """The inference of cluster dimensions with the keys ``multiway`` and ``psd``.

    One dimension without either key is the one cluster variable of the first
    milestone, unchanged; every other request is the typed
    :class:`~powermean.data.inference_requests.ClusterRequest`, which checks the form,
    the ``"psd"`` treatment and where it is valid (``specification.invalid_value``,
    ``specification.conflicting``).
    """
    if len(dimensions) == 1 and not given(multiway) and not given(psd):
        return Inference(covariance="cluster", cluster=dimensions[0])
    record: dict[str, object] = {"type": "ClusterRequest", "dimensions": dimensions}
    for key, value in (("multiway", multiway), ("psd", psd)):
        if given(value):
            record[key] = value
    return Inference(covariance="cluster", clusters=ClusterRequest.from_dict(record))


def _vcov_mapping(spec: Mapping[str, object]) -> Inference:
    """The inference of a ``vcov`` mapping: the keys of a cluster request (6(d))."""
    check_deferred_vcov(spec)
    for key in spec:
        if key == "adjustment":
            raise _unimplemented(f"the vcov key {key!r}")
        if key not in CLUSTER_KEYS:
            raise _unknown("vcov key", key, CLUSTER_KEYS)
    if "cluster" not in spec:
        raise _invalid("vcov", dict(spec), "'robust', or a mapping with 'cluster'")
    return cluster_inference(
        cluster_dimensions(spec["cluster"]),
        spec.get("multiway", OMITTED),
        spec.get("psd", OMITTED),
    )


def _vcov(spec: object) -> Inference:
    """The inference of a ``vcov`` value: ``"robust"``, a named method or a mapping."""
    check_deferred_vcov(spec)
    if isinstance(spec, str):
        if spec == "robust":
            return Inference()
        if spec in HC_METHODS:
            return Inference(covariance="hc", method=cast(HCMethod, spec))
        raise _invalid("vcov", spec, VALID_VCOV)
    if isinstance(spec, Mapping):
        return _vcov_mapping(spec)
    raise _invalid("vcov", spec, VALID_VCOV)


def resolve_inference(vcov: object | None, cluster: object | None) -> Inference:
    """The inference of ``vcov`` and of its shorthand ``cluster``, consistent.

    Parameters
    ----------
    vcov : object or None
        The explicit ``vcov``, or ``None`` where omitted.
    cluster : object or None
        The explicit ``cluster``, or ``None`` where omitted.

    Returns
    -------
    Inference
        The robust covariance where neither is given; the one that ``vcov`` names,
        a named HC method by its exact string included; the cluster covariance of
        ``cluster``, one or several dimensions.  Both given must name the same
        dimensions, in the same order.

    Raises
    ------
    SpecificationError
        A cluster given beside ``vcov="robust"``, beside a named HC method (contract,
        Section 6(a)) or beside other dimensions (``specification.conflicting``);
        ``"psd"`` outside a signed multiway request (``specification.conflicting``);
        the key ``"adjustment"`` (``specification.unimplemented``); another value
        (``specification.invalid_value``, ``specification.unknown_option``).
    """
    named = None if cluster is None else cluster_dimensions(cluster)
    if vcov is None:
        if named is None:
            return Inference()
        return cluster_inference(named)
    inference = _vcov(vcov)
    if named is not None and inference.dimensions != named:
        raise _conflicting(f"cluster={cluster!r}", f"vcov={vcov!r}")
    return inference


def ordinary_inference(
    options: Mapping[str, object], default: Inference | None = None
) -> Inference:
    """The covariance requested by a call without fixed effects (module docstring).

    Parameters
    ----------
    options : mapping
        The collected keywords of the call.
    default : Inference, optional
        The prepared problem's request, for a fit; ``None`` at a preparation.

    Returns
    -------
    Inference
        The request of the ``vcov`` and ``cluster`` given, else ``default``, else the
        robust covariance; a named HC, cluster or robust request takes the call's
        explicit ``ssc`` and ``bread`` over those of the request it keeps
        (:func:`cluster_convention`, :func:`robust_convention`).

    Raises
    ------
    SpecificationError
        The refusals of :func:`resolve_inference`; an explicit ``ssc`` or ``bread``
        outside its domain, ``None`` included (``specification.invalid_value``).
    """
    if options.get("vcov") is not None or options.get("cluster") is not None:
        found = resolve_inference(options.get("vcov"), options.get("cluster"))
    else:
        found = Inference() if default is None else default
    if found.covariance == "cluster":
        return cluster_convention(found, options)
    if found.covariance != "hc":
        return robust_convention(found, options)
    ssc = explicit_ssc(options["ssc"]) if "ssc" in options else found.ssc
    bread = explicit_bread(options["bread"]) if "bread" in options else found.bread
    return replace(found, ssc=ssc, bread=bread)


def cluster_convention(found: Inference, options: Mapping[str, object]) -> Inference:
    """A cluster request with the explicit ``ssc`` and ``bread`` of its call.

    The call's ``ssc`` and ``bread``, beside its cluster request or alone at a fit of
    a prepared one, replace those of the request it keeps, validated by their domains
    (``specification.invalid_value``, ``None`` included) and recorded with the typed
    request; omitted, the request keeps its own.  An explicit ``"stata"`` convention
    is recorded as explicit too (D65 6(e)), while ``bread="observed"`` without an
    explicit ``ssc`` on a single cluster keeps the record of the first milestone.
    """
    if "ssc" not in options and "bread" not in options:
        return found
    ssc = explicit_ssc(options["ssc"]) if "ssc" in options else found.ssc
    bread = explicit_bread(options["bread"]) if "bread" in options else found.bread
    clusters = found.clusters
    if clusters is None:
        if not given(ssc) and bread == "observed":
            return found
        if found.cluster is None:
            raise ValueError("a cluster request names its dimensions")
        clusters = ClusterRequest((found.cluster,))
    return Inference(covariance="cluster", clusters=clusters, ssc=ssc, bread=bread)


def robust_convention(found: Inference, options: Mapping[str, object]) -> Inference:
    """The robust request with the explicit ``ssc`` and ``bread`` of its call.

    The call's ``ssc`` and ``bread``, beside the robust request or alone at a fit of
    a prepared one, replace those of the request it keeps, validated by their domains
    (``specification.invalid_value``, ``None`` included) and recorded with the
    request; omitted, the request keeps its own.  An explicit ``"stata"`` is recorded
    as explicit too (D65 6(e)), while ``bread="observed"`` without an explicit ``ssc``
    keeps the default record of the first milestone.
    """
    if found.covariance != "robust":
        raise ValueError("the request is not the robust covariance")
    if "ssc" not in options and "bread" not in options:
        return found
    ssc = explicit_ssc(options["ssc"]) if "ssc" in options else found.ssc
    bread = explicit_bread(options["bread"]) if "bread" in options else found.bread
    return Inference(covariance="robust", ssc=ssc, bread=bread)


# --------------------------------------------------------------------- the solver


def resolve_solver(value: object | None) -> Solver:
    """Newton remains the default; IOLS is an explicit optional no-FE solver."""
    if value is None or value == DEFAULT_SOLVER:
        return DEFAULT_SOLVER
    if value == "iols":
        return "iols"
    raise _invalid("solver", value, messages.format_keys(SOLVERS))


def resolve_iols_solver_options(
    solver_options: object | None, tol: object | None
) -> tuple[IolsOptions, SolverOptions]:
    """Reuse the accepted IOLS and common certificate option mapping."""
    if solver_options is None:
        iols_opts = IolsOptions()
        cert_opts = resolve_solver_options(None, tol)
    elif isinstance(solver_options, IolsOptions):
        iols_opts = resolve_iols_options(solver_options)
        cert_opts = resolve_solver_options(None, tol)
    elif isinstance(solver_options, Mapping):
        cert_sub = {k: v for k, v in solver_options.items() if k in _CERT_KEYS}
        iols_sub = {k: v for k, v in solver_options.items() if k not in _CERT_KEYS}
        iols_opts = IolsOptions.from_dict(iols_sub)
        cert_opts = resolve_solver_options(cert_sub, tol)
    else:
        raise _invalid(
            "solver_options",
            solver_options,
            "complete IolsOptions records, or mappings of solver option "
            "names to values",
        )
    options_to_kernel_control(iols_opts)
    return iols_opts, cert_opts


def _top_level_tol(tol: object) -> float:
    """The top-level ``tol`` validated by the canonical domain of the option."""
    resolved = DOMAINS["tol"].resolve(tol)
    if resolved is None:
        raise _invalid("tol", tol, DOMAINS["tol"].valid)
    return float(resolved)


def _snapshot_values(record: SolverOptions) -> dict[str, object]:
    """The stored values of a snapshot record, by option, before their validation.

    Read field by field from the instance's own stored state (``vars``), never from
    the defaults that the class declares, so that the canonical table validates what
    the record holds and not what its constructor once accepted; a record whose
    stored state lacks a field is not a complete snapshot and is refused.
    """
    stored = vars(record)
    values: dict[str, object] = {}
    for name in OPTION_NAMES:
        value = stored.get(name, _ABSENT)
        if value is _ABSENT:
            raise _invalid("solver_options", record, SNAPSHOTS)
        values[name] = value
    return values


def resolve_solver_options(
    solver_options: object | None, tol: object | None
) -> SolverOptions:
    """The resolved options of ``solver_options`` and the shorthand ``tol``.

    Parameters
    ----------
    solver_options : mapping, SolverOptions or None
        The explicit ``solver_options``, or ``None`` where omitted: a flat mapping
        of option names to values, or a complete resolved record.
    tol : object or None
        The explicit ``tol``, or ``None`` where omitted (the caller reads the
        presence of the keyword: :func:`_explicit_tol`).

    Returns
    -------
    SolverOptions
        The canonical record (the module docstring): the defaults; the mapping over
        them; the record validated again, value by value, against the canonical
        table; the top-level ``tol`` over them where the mapping has no ``tol``
        key; the one value where both are given and equal.

    Raises
    ------
    SpecificationError
        An unknown key or a value outside its domain, by
        :func:`~powermean.solve.options.resolve_options` and the canonical domains,
        for a mapping and for the stored values of a record alike; a record that
        lacks a field (``specification.invalid_value``);
        ``specification.conflicting`` where both give a valid, unequal ``tol``.
    """
    supplied = False
    if solver_options is None:
        base = resolve_options({})
    elif isinstance(solver_options, SolverOptions):
        base, supplied = resolve_options(_snapshot_values(solver_options)), True
    else:
        base = resolve_options(solver_options)
        supplied = isinstance(solver_options, Mapping) and "tol" in solver_options
    if tol is None:
        return base
    top = _top_level_tol(tol)
    if not supplied:
        return replace(base, tol=top)
    if top == base.tol:
        return base
    raise _conflicting(f"tol={tol!r}", f"solver_options tol={base.tol!r}")


def _explicit_tol(options: Mapping[str, object]) -> object | None:
    """The ``tol`` keyword where it is present, whatever it holds; ``None`` if absent.

    Presence, not value, tells a supplied ``tol`` from an omitted one: a keyword
    given as ``None`` is a supplied value, outside the canonical domain, and is
    refused here before any comparison with ``solver_options``.
    """
    if "tol" not in options:
        return None
    tol = options["tol"]
    if tol is None:
        raise _invalid("tol", tol, DOMAINS["tol"].valid)
    return tol


# ----------------------------------------------------------- the other keywords


def resolve_flag(value: object, argument: str) -> bool:
    """A keyword that must be a ``bool``."""
    if not isinstance(value, bool):
        raise _invalid(argument, value, "True or False")
    return value


def resolve_on_failure(value: object | None) -> OnFailure:
    """``"raise"`` (the default) or ``"return"``."""
    if value is None:
        return "raise"
    for choice in ON_FAILURE:
        if value == choice:
            return choice
    raise _invalid("on_failure", value, messages.format_keys(ON_FAILURE))


def resolve_start(value: object | None) -> FloatArray | None:
    """One starting vector on the reported scale, owned; ``None`` where omitted.

    Accepted at every order, with the same domain and shape rules: at ``omega = 0``
    the vector is mapped and recorded, and the least-squares solve does not read it
    (the module docstring).  A list of vectors is the multistart of the
    instrumental systems (milestone M4).
    """
    if value is None:
        return None
    if (
        isinstance(value, Sequence)
        and value
        and all(
            isinstance(item, Sequence | np.ndarray) and not isinstance(item, str)
            for item in value
        )
    ):
        raise _unimplemented("a list of starts (multistart)")
    try:
        start = np.asarray(cast("ArrayLike", value), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise _invalid("start", value, START) from error
    if start.ndim != 1 or not start.size or not np.isfinite(start).all():
        raise _invalid("start", value, START)
    return _immutable(start)


def resolve_weight_kind(
    weights: object | None, weight_type: object | None
) -> WeightKind:
    """The stated kind of the weights; ``weight_type`` needs ``weights``."""
    if weight_type is None:
        return "analytic"
    if weights is None:
        raise _conflicting(f"weight_type={weight_type!r}", "weights=None")
    for kind in WEIGHT_KINDS:
        if weight_type == kind:
            return kind
    raise _invalid("weight_type", weight_type, messages.format_keys(WEIGHT_KINDS))


def resolve_name(value: object | None, argument: str) -> str | None:
    """A column name or an expression: a nonempty string, or ``None`` where omitted."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _invalid(argument, value, "a nonempty column name or expression")
    return value


# ------------------------------------------------------------------- the records


@dataclass(frozen=True)
class Preparation:
    """What the sample construction reads, normalized (the module docstring)."""

    positive_only: bool
    weights: str | None
    weight_kind: WeightKind
    offset: str | None
    exposure: str | None
    inference: Inference
    subset: object
    retain: RetainedColumns = field(default_factory=lambda: RetainedColumns(()))
    fe_vcov: FEVcovRequest = "robust"
    ssc: str | ConventionValues | Omitted = OMITTED
    bread: FEBread = "observed"
    explicit_vcov: bool = False
    cancel: str | Literal[True] | None = None
    bias_correction: BiasRequest = None
    bias_group: str | None = None
    explicit_cancel: bool = False
    explicit_bias_correction: bool = False
    explicit_cluster: bool = False


@dataclass(frozen=True)
class Specification:
    """The typed records of one fit, normalized (the module docstring)."""

    estimator: Estimator
    inference: Inference
    options: SolverOptions
    solver: Solver
    start: FloatArray | None
    on_failure: OnFailure
    keep_influence: bool
    positive_only: bool | None
    cancel: str | Literal[True] | None = None
    fe_vcov: FEVcovRequest = "robust"
    ssc: str | ConventionValues | Omitted = OMITTED
    bread: FEBread = "observed"
    explicit_vcov: bool = False
    fe_solver_options: ResolvedFESolverOptions | None = None
    iols_options: IolsOptions | None = None
    bias_correction: BiasRequest = None
    bias_group: str | None = None
    root_options: RootOptions | None = None
    explicit_cancel: bool = False
    explicit_bias_correction: bool = False
    explicit_cluster: bool = False
    # R60, R61, R68: the sample analysis of the routes without fixed effects.
    sample_analysis: str = "light"
    certification: Certification = "convergence"


def resolve_certification(value: object) -> Certification:
    """Resolve the explicit point-admission policy, independently of sampling."""
    if not isinstance(value, str) or value not in CERTIFICATIONS:
        raise _invalid("certification", value, messages.format_keys(CERTIFICATIONS))
    return cast("Certification", value)


def _ordinary_analysis(value: object) -> str:
    """The ``sample_analysis`` of a fit without fixed effects (R68)."""
    if value not in ("light", "exact"):
        raise _invalid(
            "sample_analysis", value, messages.format_keys(("light", "exact"))
        )
    return str(value)


def _root_solver_options(
    estimator: Estimator, solver_options: object | None, tol: object | None
) -> tuple[SolverOptions, RootOptions | None]:
    """The resolved options, and the root-Newton options of a fit outside ``[1, 2]``.

    A convex or log-OLS fit resolves ``solver_options`` as before and has no root
    options, so that a root key stays unknown there.  A fit outside ``[1, 2]`` reads
    the six root keys of ``design/02``, Section 5.7, from a mapping (each validated by
    the domains of :class:`~powermean.solve.cancelled_records.RootOptions`, the
    defaults where omitted) and every other key as before; a snapshot record leaves
    the root options at their defaults.  An unknown key is refused with every valid
    key of the route.
    """
    if estimator.route != "power" or not outside_convex(estimator.variance):
        return resolve_solver_options(solver_options, tol), None
    if not isinstance(solver_options, Mapping):
        return resolve_solver_options(solver_options, tol), RootOptions()
    valid = (*OPTION_NAMES, *ROOT_DOMAINS)
    for key in solver_options:
        if key not in valid:
            raise _unknown("solver option", key, valid)
    root = {key: value for key, value in solver_options.items() if key in ROOT_DOMAINS}
    other = {
        key: value for key, value in solver_options.items() if key not in ROOT_DOMAINS
    }
    return resolve_solver_options(other, tol), RootOptions.from_dict(root)


def _iols_specification(
    options: Mapping[str, object], inference: Inference
) -> Specification:
    """Normalize only the new IOLS branch; leave current Newton/FE ordering intact."""
    estimator = resolve_estimator(options, solver="iols")
    requested = ordinary_inference(options, inference)
    positive_only = options.get("positive_only")
    positive = (
        None if positive_only is None else resolve_flag(positive_only, "positive_only")
    )
    on_failure = resolve_on_failure(options.get("on_failure"))
    keep = resolve_flag(options.get("keep_influence", True), "keep_influence")
    start = resolve_start(options.get("start"))
    if estimator.mean.omega <= 0.0:
        refuse_iols(
            f"nonpositive mean order omega={estimator.mean.omega!r} "
            "(including log OLS at omega=0)"
        )
    if start is not None:
        refuse_iols("user-supplied start values")
    iols_opts, cert_opts = resolve_iols_solver_options(
        options.get("solver_options"), _explicit_tol(options)
    )
    return Specification(
        estimator=estimator,
        inference=requested,
        options=cert_opts,
        solver="iols",
        start=None,
        on_failure=on_failure,
        keep_influence=keep,
        positive_only=positive,
        iols_options=iols_opts,
        certification=resolve_certification(options.get("certification", "convergence")),
    )


def preparation_of(
    options: Mapping[str, object], *, has_fixed_effects: bool = False
) -> Preparation:
    """The :class:`Preparation` of the collected keywords of ``prepare`` or ``fit``."""
    weights = resolve_name(options.get("weights"), "weights")
    offset = resolve_name(options.get("offset"), "offset")
    exposure = resolve_name(options.get("exposure"), "exposure")
    if offset is not None and exposure is not None:
        raise _conflicting(f"offset={offset!r}", f"exposure={exposure!r}")
    pos_only = resolve_flag(options.get("positive_only", False), "positive_only")
    w_kind = resolve_weight_kind(weights, options.get("weight_type"))
    if not has_fixed_effects:
        return Preparation(
            positive_only=pos_only,
            weights=weights,
            weight_kind=w_kind,
            offset=offset,
            exposure=exposure,
            inference=ordinary_inference(options),
            subset=options.get("subset"),
        )
    cancel = resolve_cancel(options.get("cancel"), has_fixed_effects=True)
    retain = resolve_retain(options.get("retain"))
    fe_vcov, ssc_val, bread_val, explicit_vcov = resolve_fe_vcov(
        options.get("vcov"),
        options.get("cluster"),
        ssc=options.get("ssc", OMITTED),
        bread=options.get("bread", "observed"),
        cancel=cancel,
    )
    inf = Inference()
    return Preparation(
        positive_only=pos_only,
        weights=weights,
        weight_kind=w_kind,
        offset=offset,
        exposure=exposure,
        inference=inf,
        subset=options.get("subset"),
        retain=retain,
        fe_vcov=fe_vcov,
        ssc=ssc_val,
        bread=bread_val,
        explicit_vcov=explicit_vcov,
        cancel=cancel,
        bias_correction=resolve_bias_correction(options.get("bias_correction", False)),
        bias_group=resolve_name(options.get("bias_group"), "bias_group"),
        explicit_cancel="cancel" in options or cancel is not None,
        explicit_bias_correction="bias_correction" in options,
        explicit_cluster=options.get("cluster") is not None,
    )


def specification_of(
    options: Mapping[str, object],
    inference: Inference,
    *,
    has_fixed_effects: bool = False,
    prepared_fe: tuple[
        FEVcovRequest,
        str | ConventionValues | Omitted,
        FEBread,
        bool,
        str | Literal[True] | None,
        str | None,
        bool,
    ]
    | None = None,
    prepared_bias: BiasRequest = None,
) -> Specification:
    """The :class:`Specification` of the collected keywords of a fit.

    ``inference`` is the default of the prepared problem, which an explicit ``vcov``
    or ``cluster`` of the fit replaces, and whose named HC method takes an explicit
    ``ssc`` or ``bread`` of the fit (:func:`ordinary_inference`).
    """
    if not has_fixed_effects:
        if options.get("solver") == "iols":
            return _iols_specification(options, inference)
        estimator = resolve_estimator(options)
        requested = ordinary_inference(options, inference)
        positive_only = options.get("positive_only")
        solver_options, root_options = _root_solver_options(
            estimator, options.get("solver_options"), _explicit_tol(options)
        )
        return Specification(
            estimator=estimator,
            inference=requested,
            options=solver_options,
            solver=resolve_solver(options.get("solver")),
            start=resolve_start(options.get("start")),
            on_failure=resolve_on_failure(options.get("on_failure")),
            keep_influence=resolve_flag(
                options.get("keep_influence", True), "keep_influence"
            ),
            positive_only=None
            if positive_only is None
            else resolve_flag(positive_only, "positive_only"),
            root_options=root_options,
            sample_analysis=_ordinary_analysis(options.get("sample_analysis", "light")),
            certification=resolve_certification(
                options.get("certification", "convergence")
            ),
        )
    omega = resolve_omega(options.get("omega", DEFAULT_OMEGA))
    prep_vcov, prep_ssc, prep_bread, prep_explicit, prep_cancel, prep_bias_group, prep_cluster = (
        ("robust", OMITTED, "observed", False, None, None, False)
        if prepared_fe is None
        else prepared_fe
    )
    cancel = (
        resolve_cancel(options["cancel"], has_fixed_effects=True)
        if "cancel" in options
        else prep_cancel
    )
    variance = resolve_fe_variance(
        omega, options.get("tau"), options.get("variance"), cancel=cancel
    )
    estimator = Estimator(mean=PowerMean(omega), variance=variance)
    if (
        options.get("vcov") is not None
        or options.get("cluster") is not None
        or "ssc" in options
        or "bread" in options
    ):
        # The stored cancelled-group request is already resolved. A convention
        # or bread override inherits it after validating the new settings.
        inherited = None if prep_vcov == "cluster_cancelled" else prep_vcov
        raw_vcov = (
            options.get("vcov")
            if (options.get("vcov") is not None or options.get("cluster") is not None)
            else (inherited if prep_explicit else None)
        )
        fe_vcov, ssc_val, bread_val, explicit_vcov = resolve_fe_vcov(
            raw_vcov,
            options.get("cluster"),
            ssc=options.get("ssc", prep_ssc),
            bread=options.get("bread", prep_bread),
            cancel=cancel,
        )
        if not explicit_vcov and prep_explicit:
            fe_vcov = prep_vcov
            explicit_vcov = True
    else:
        fe_vcov, ssc_val, bread_val, explicit_vcov = (
            prep_vcov,
            prep_ssc,
            prep_bread,
            prep_explicit,
        )
    if cancel is not None and bread_val != "observed":
        raise _invalid("bread", bread_val, "'observed'")
    solver = resolve_fe_solver(options.get("solver"))
    start = resolve_start(options.get("start"))
    on_failure = resolve_on_failure(options.get("on_failure"))
    keep_influence = resolve_flag(options.get("keep_influence", True), "keep_influence")
    positive_only = options.get("positive_only")
    pos_flag = (
        None if positive_only is None else resolve_flag(positive_only, "positive_only")
    )
    fe_controls = options.get("solver_options", {})
    tol = _explicit_tol(options)
    iols_options = None
    if solver == "iols":
        if cancel is not None:
            raise _unimplemented("FE-IOLS with cancelled or mixed fixed effects")
        if omega != 0 and options.get("certification") == "full":
            raise _unimplemented("full certification of nonlinear FE-IOLS fits")
        if isinstance(fe_controls, IolsOptions):
            iols_options = resolve_iols_options(fe_controls)
            fe_controls = {}
        elif isinstance(fe_controls, SolverOptions) and omega != 0:
            raise _unimplemented("a Newton SolverOptions record on an FE-IOLS fit")
        elif isinstance(fe_controls, Mapping):
            common = {k: v for k, v in fe_controls.items() if k not in IOLS_OPTION_NAMES}
            settings = {k: v for k, v in fe_controls.items() if k in IOLS_OPTION_NAMES}
            if omega != 0:
                supported = {"tol", "gradient_tol", "basis_backend", "sample_request"}
                unavailable = [str(key) for key in common if key not in supported]
                if unavailable:
                    raise _unimplemented(f"FE-IOLS solver options {', '.join(unavailable)}")
            iols_options = IolsOptions.from_dict(settings) if settings else None
            fe_controls = common
        if iols_options is not None:
            if omega == 0:
                raise _unimplemented("IOLS iteration options on direct fixed-effect log-OLS")
            if iols_options.backend_explicit and iols_options.iols_backend != "numpy":
                raise _unimplemented("the no-fixed-effect C++ IOLS backend on a fixed-effect fit")
    if isinstance(fe_controls, SolverOptions):
        fe_controls = resolve_solver_options(fe_controls, tol).to_dict()
    fe_solver_opts = resolve_fe_solver_options(
        fe_controls,
        tol,
        cancel=cancel,
        selected_root=solver == "newton" and cancel is None and omega != 0 and outside_convex(variance),
        sample_analysis=options.get("sample_analysis", "light"),
        keep_singletons=resolve_flag(
            options.get("keep_singletons", False), "keep_singletons"
        ),
    )
    bias = (
        resolve_bias_correction(options["bias_correction"])
        if "bias_correction" in options
        else prepared_bias
    )
    if solver == "iols" and (
        bias is not None or (isinstance(fe_vcov, ClusterRequest) and fe_vcov.adjustment == "wz")
    ):
        raise _unimplemented("FE-IOLS with fixed-effect bias corrections")
    return Specification(
        estimator=estimator,
        inference=inference,
        options=fe_solver_opts.solver_options,
        solver=solver,
        start=start,
        on_failure=on_failure,
        keep_influence=keep_influence,
        positive_only=pos_flag,
        cancel=cancel,
        fe_vcov=fe_vcov,
        ssc=ssc_val,
        bread=bread_val,
        explicit_vcov=explicit_vcov,
        fe_solver_options=fe_solver_opts,
        iols_options=iols_options,
        bias_correction=bias,
        bias_group=resolve_name(
            options.get("bias_group", prep_bias_group), "bias_group"
        ),
        explicit_cancel="cancel" in options or cancel is not None,
        explicit_bias_correction=(
            "bias_correction" in options or prepared_bias is not None
        ),
        explicit_cluster=(
            options.get("cluster") is not None
            or (options.get("vcov") is None and prep_cluster)
        ),
        certification=resolve_certification(options.get("certification", "convergence")),
    )


def fixed_values(options: Mapping[str, object], fixed: Mapping[str, object]) -> None:
    """A convenience wrapper's fixed values against the explicit ones of the call.

    An explicit value equal to the fixed one is accepted; a contradictory one is
    refused (``specification.conflicting``), never overridden silently.  ``tau``
    fixed by a wrapper also refuses an explicit ``variance``.
    """
    for key, value in fixed.items():
        if key in options and not _same_number(options[key], value):
            raise _conflicting(f"{key}={options[key]!r}", f"{key}={value!r} (fixed)")
    if "tau" in fixed and "variance" in options:
        raise _conflicting(
            f"variance={options['variance']!r}", f"tau={fixed['tau']!r} (fixed)"
        )


def _same_number(value: object, fixed: object) -> bool:
    """Whether an explicit number equals the fixed one: a real, not a Boolean."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return False
    return bool(value == fixed)
