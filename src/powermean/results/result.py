"""The result object of a fit.

A :class:`Result` holds the :class:`~powermean.results.retained.RetainedFit` that
:func:`powermean.results.handoff.bind` formed, and exposes the names ``coef``, ``se``,
``vcov``, ``confint``, ``tidy``, ``summary``, ``predict`` and ``influence``, and the
attributes ``certificate``, ``sample``, ``estimator`` and ``provenance``.  It is an
internal class: the package does not export its name.

``effect`` and a separate ``effects`` target table use a shared numeric reporting
context, without changing the coefficient panel.  The additive ``contrast`` method
replays two explicit raw regressor configurations in the fitted design, holding fixed
effects and offsets fixed. Local derivatives have internal typed support; a shared
table/export API is not exposed.  Coefficient combinations and restrictions use the same
context on demand; redundant restrictions count once under the machine-precision rank
rule, and a discrepancy with an untestable covariance-range component receives no
p-value.

Every quantity is bound to the same point, equation, rows and coordinate basis, and
mapped once by the order scale: the coefficients ``beta = theta / d / omega``, the
covariance ``V / (d d') / omega^2`` entry by entry, the standard errors ``s / d /
|omega|``, the coefficient influences ``A s_i / d / omega`` after the bread map; a
negative order reverses the signed maps and not the standard errors; at ``omega = 0``
the order multiplier is absent and the inverse column scaling remains.  Tables and
series are fresh copies whose edition changes nothing retained; no method hands out a
retained array, the fitted ``ModelSpec`` or a mutable buffer, and no attribute or
refusal hands out a retained record: the certificate, and the last state and certificate
that a :class:`~powermean.errors.ConvergenceError` carries, are re-formed on every
access with arrays of their own (:mod:`powermean.results.owned`), since the shape of an
array over immutable bytes is not immutable, and an edit of a record handed out must
reach nothing retained.  The labels of a prediction are owned copies of the caller's
Index, by the rule of the preparation (``powermean._prepare.compose``): the same type,
names, levels, categories, duplicates and order, never the caller's label or name
objects.

Inference is withheld where the point is not certified: a failed solve keeps its last
state and its diagnostics, and ``se``, ``vcov``, ``confint``, ``tidy``, ``influence``
and ``predict`` raise :class:`~powermean.errors.ConvergenceError` with the status, the
last state and the certificate, while ``coef`` reports the point and ``summary`` prints
it as uncertified.  On the linear route the fresh certificate
(:mod:`powermean.solve.linear_certificate`) decides as the joint one does; a bare linear
candidate handed over without its conclusion has no certificate and no status, and its
inference and prediction are refused as not available without that certificate, while
its coefficients and retained components are reported.  Where no point exists, ``coef``
is withheld as well, with the last state that exists and no certificate. Degenerate
inference at an exact root reports zero standard errors, undefined ratios and missing
intervals.

A later covariance (``vcov``) is formed again from the retained primitives by the
convention of the fit, for ``"robust"`` or one classification retained with the fit, or,
for the exact string of a named HC method, ``"robust"`` or a typed cluster request of
retained dimensions (``{"cluster": "a + b"}`` with ``"multiway"`` and ``"psd"``) with
the explicit ``ssc`` and ``bread`` of its call, by the
retained adapters at the certified point (:mod:`powermean.results.active_covariance`);
the covariance requested at the fit is cached and served without them, so that
``keep_influence=False`` keeps the default available while a request that needs the
discarded contributions is refused and nothing is rebuilt from the certificate.
``with_vcov`` returns a view whose standard errors, tables, summary, effects and tests
read the covariance it names, under that covariance's reference (normal, or ``t`` with
its degrees of freedom), while its coefficients, point, status and certificate are the
fit's.  A prediction replays the owned fitted right-hand side on the caller's rows and
never learns from them (:mod:`powermean.results.prediction`), and an offset or exposure
given as an expression is replayed the same way from the caller's original columns
(:func:`powermean.results.prediction.expression_offset`); its one keyword, ``type``, as
in ``predict(type="power_mean")``, is declared as the typed record
:class:`PredictionOptions` of the keyword collector and validated there, so that an
unknown keyword and a kind that is not available are refused with their identifiers.
The reference of the active covariance gives the statistics, the p-values and the
intervals: the normal reference of the ``"stata"`` convention, or the ``t`` of the
convention in force of a named method or of a cluster request.
"""

from __future__ import annotations

import copy
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, Unpack, overload

import numpy as np
import pandas as pd

from powermean import messages
from powermean._prepare.compose import _owned_index
from powermean.data.request_values import OMITTED, choice, given
from powermean.data.specs import Estimator
from powermean.effects.targets import (
    CovarianceProjection,
    IntervalKind,
    ReportingContext,
    ReportingPoint,
    rounded_coordinate,
)
from powermean.errors import ConvergenceError, SpecificationError
from powermean.model.log_affine import AffinePoint
from powermean.model.represented_point import response_residuals
from powermean.model.variance import FloatArray
from powermean.results import citations, covariance, naming, prediction
from powermean.results.absorbed_owned import RetainedCertificateSnapshot
from powermean.results.active_covariance import (
    answer,
    fe_keywords,
    t_columns,
    view_provenance,
)
from powermean.results.contrast_reporting import ContrastResult, contrast_result
from powermean.results.effect_design import simple_columns
from powermean.results.effect_reporting import (
    EffectResult,
    TargetInfluenceProvider,
    context_snapshot,
    effect_result,
    effects_table,
)
from powermean.results.fe_helpers import detached_record
from powermean.results.fe_result_backends import FEBackend
from powermean.results.fe_sample import FESampleView
from powermean.results.indefinite import retained_indefinite
from powermean.results.owned import (
    owned_any_certificate,
    owned_candidate,
    owned_linear,
)
from powermean.results.prediction import Prediction, PredictionOptions, prediction_kind
from powermean.results.provenance import Provenance, _frozen, provenance
from powermean.results.restriction_reporting import (
    CombinationResult,
    RestrictionResult,
    equality_result,
    linear_result,
    nonlinear_result,
    restriction_result,
)
from powermean.results.retained import AnyCertificate, CovarianceRecord, RetainedFit
from powermean.results.retained_gamma import RetainedGammaResult
from powermean.results.sample import SampleView
from powermean.results.summary import convergence_text, render
from powermean.results.table_frame import cite_frame
from powermean.solve.cancelled_records import CancelledCertificate
from powermean.solve.iols.normalization import IolsScaleFailure

if TYPE_CHECKING:
    from powermean.results.saturated import SaturatedCovariance

InfluenceUnit = Literal["sampling", "row"]
INFLUENCE_UNITS: tuple[InfluenceUnit, ...] = ("sampling", "row")
INFERENCE_STATUS: tuple[str, ...] = ("ok", "degenerate", "missing")
LINEAR_FEATURE = "the certificate of the linear path, which {need} needs"


def normal_quantile(level: float) -> float:
    """``q`` with ``P(|Z| <= q) = level`` under the standard normal distribution."""
    if not isinstance(level, float) or not 0 < level < 1:
        raise ValueError("level must be a float strictly between zero and one")
    return statistics.NormalDist().inv_cdf((1 + level) / 2)


def two_sided_p(statistic: FloatArray) -> FloatArray:
    """``P(|Z| >= |z|)`` under the standard normal, NaN where ``z`` is undefined."""
    values = np.full(statistic.shape, np.nan)
    for position, value in enumerate(statistic.tolist()):
        if not math.isnan(value):
            values[position] = math.erfc(abs(value) / math.sqrt(2.0))
    return values


def not_certified(result: Result) -> ConvergenceError:
    """The refusal of inference of a result that is not certified.

    The error that the result's inference raises, for the dispatch of the fit with
    ``on_failure="raise"``: the status, the last state (the solver's candidate, the
    linear candidate, the pre-iteration failure or the supplied certificate) and the
    certificate, as owned copies.
    """
    return result._withheld()


class Result:
    """The result of a fit (module docstring).

    Parameters
    ----------
    retained : RetainedFit
        The state that :func:`powermean.results.handoff.bind` formed.

    Attributes
    ----------
    certificate : Certificate, LinearCertificate or None
        The authentic certificate of the point, as supplied: the joint one on the
        power route, the fresh linear one on the linear route; ``None`` where no
        point was certified (no point exists, or a bare linear candidate).
    sample : SampleView
        The sample of the fit: positions, labels, accounting and counts.
    estimator : Estimator
        The estimator record.
    provenance : Provenance
        What ran.
    """

    __slots__ = ("_fe", "_fit", "_provenance", "_sample", "_view")

    def __init__(self, retained: RetainedFit | FEBackend) -> None:
        """Hold a typed retained fit or its FE capability adapter."""
        self._fit: RetainedFit | None = None
        self._fe: FEBackend | None = None
        # The active covariance of a view (with_vcov); None: the fit's own.
        self._view: CovarianceRecord | SaturatedCovariance | None = None
        self._sample: SampleView | FESampleView
        if isinstance(retained, RetainedFit):
            self._fit = retained
            self._sample = SampleView(
                retained.sample,
                retained.labels,
                retained.columns,
                retained.subset_missing,
                retained.design.columns,
                exhausted=retained.exhausted,
            )
            self._provenance = provenance(retained)
        else:
            self._fe = retained
            try:
                self._sample = retained.sample
                self._provenance = retained.provenance
            except AttributeError as error:
                if error.obj is retained and error.name in ("sample", "provenance"):
                    raise TypeError(
                        "retained must be a RetainedFit or a fixed-effect backend"
                    ) from error
                raise
            covariance_record = self._provenance.covariance or {}
            bias = self._provenance.options.get("bias_correction")
            if (
                covariance_record.get("adjustment") == "wz"
                or (
                    isinstance(bias, Mapping)
                    and bias.get("method") == "wz"
                    and bias.get("status") == "applied"
                )
            ):
                self._provenance = replace(
                    self._provenance,
                    references=(
                        *self._provenance.references, citations.REGISTRY[citations.WZ]
                    ),
                )

    @property
    def _retained(self) -> RetainedFit:
        """The no-FE state, available only on its unchanged branch."""
        assert self._fit is not None
        return self._fit

    # -------------------------------------------------------------- attributes

    @property
    def certificate(
        self,
    ) -> (
        AnyCertificate
        | RetainedCertificateSnapshot
        | CancelledCertificate
        | RetainedGammaResult
        | None
    ):
        """The authentic certificate of the point, as supplied; a fresh owned copy.

        The same values, quantities, gates and diagnostics on every access, with
        arrays of their own: an edit of a copy handed out reaches nothing retained.
        """
        if self._fe is not None:
            return self._fe.certificate
        retained = self._retained
        if (
            isinstance(retained.sample_failure, RetainedGammaResult)
            and retained.status == "no_finite_root"
        ):
            return detached_record(retained.sample_failure)
        certificate = retained.certificate
        return None if certificate is None else owned_any_certificate(certificate)

    @property
    def success(self) -> bool:
        """Whether the fitted point was admitted under its requested policy."""
        return self._retained.admitted if self._fe is None else self._fe.success

    def _indefinite_root(self) -> bool:
        """Whether the fit is a certified root of indefinite curvature (ruling 78).

        Read from the final certificate's own record
        (:mod:`powermean.results.indefinite`); no copy and no computation.
        """
        if self._fe is not None:
            return self._fe._indefinite_root()
        return retained_indefinite(self._retained)

    @property
    def sample(self) -> SampleView | FESampleView:
        """The sample of the fit."""
        return self._sample

    @property
    def estimator(self) -> Estimator:
        """The estimator record."""
        return self._fe.estimator if self._fe is not None else self._retained.estimator

    @property
    def provenance(self) -> Provenance:
        """What ran."""
        return self._provenance

    def _record_gppml(self, record: Mapping[str, object]) -> None:
        """Bind the observed variance stages before returning the fit."""
        provenance = self._provenance
        references = provenance.references
        reference = citations.REGISTRY[citations.GPPML]
        if reference not in references:
            references = (*references, reference)
        self._provenance = replace(
            provenance, gppml=_frozen(record), references=references
        )

    # ---------------------------------------------------------------- gates

    def _names(self) -> pd.Index[str]:
        """The coefficient names as an index labeled ``term``."""
        if self._fe is not None:
            return self._fe._names()
        return pd.Index(list(self._retained.names), name="term")

    def _withheld(self) -> ConvergenceError:
        """The refusal of inference where the point is not certified.

        The last state (the solver's candidate, the linear candidate with its
        reason, the pre-iteration failure, or the supplied certificate) and the
        certificate
        travel as owned copies: the error is the caller's to inspect, and an edit of
        what it carries reaches nothing retained.
        """
        if self._fe is not None:
            return self._fe._withheld()
        retained = self._retained
        status = retained.status
        if status is None:
            raise ValueError("a point without a certificate has no status")
        certificate = self.certificate
        last_state: object = certificate
        if retained.candidate is not None:
            last_state = owned_candidate(retained.candidate)
        elif retained.linear is not None:
            last_state = owned_linear(retained.linear)
        elif isinstance(retained.failure, IolsScaleFailure):
            last_state = replace(retained.failure)
        elif retained.failure is not None:
            last_state = retained.failure
        elif retained.sample_failure is not None and certificate is None:
            last_state = detached_record(retained.sample_failure)
        identifier = "convergence.not_certified"
        fields: dict[str, object] | None = None
        if retained.certification == "convergence":
            if retained.inference_failure is not None:
                identifier = "convergence.inference_failed"
                detail = retained.inference_failure
            elif retained.convergence is not None:
                identifier = ("convergence.equation_check_failed" if status == "equation_check_failed"
                              else "convergence.not_converged")
                detail = retained.convergence.message
            else:
                identifier = "convergence.not_converged"
                detail = getattr(retained.failure, "message", None) or status
            fields = {"reason": detail}
        if retained.unusable_coefficients:
            identifier = "convergence.unusable_covariance"
            fields = {"coefficients": messages.format_keys(retained.unusable_coefficients)}
        selected_certificate = retained.certificate
        if (
            selected_certificate is not None
            and selected_certificate.secondary == ("coefficient",)
            and selected_certificate.reported is not None
        ):
            errors = selected_certificate.reported.standard_errors
            unusable = np.flatnonzero(~np.isfinite(errors) | (errors < 0))
            if unusable.size:
                identifier = "convergence.unusable_covariance"
                fields = {
                    "coefficients": messages.format_keys(
                        [retained.names[int(i)] for i in unusable]
                    )
                }
        error = ConvergenceError(
            identifier,
            fields,
            status=status,
            last_state=last_state,
            certificate=certificate,
        )
        if isinstance(last_state, IolsScaleFailure):
            error.add_note(last_state.message)
        return error

    def _linear_refusal(self, need: str) -> SpecificationError:
        """The refusal of what a bare linear candidate cannot give: no certificate."""
        return SpecificationError(
            "specification.unimplemented",
            {"feature": LINEAR_FEATURE.format(need=need)},
        )

    def _theta(self) -> FloatArray:
        """The point in the coordinates of the solver, where one was formed."""
        retained = self._retained
        if retained.theta is None:
            if retained.status is not None:
                raise self._withheld()
            raise self._linear_refusal("a point of a rank-deficient linear solve")
        if not np.isfinite(retained.theta).all():
            raise self._withheld()
        return retained.theta

    def _certified_default(self, need: str) -> CovarianceRecord | SaturatedCovariance:
        """The default covariance of a certified point, for ``need``."""
        retained = self._retained
        if retained.estimator.route == "linear" and retained.status is None:
            raise self._linear_refusal(need)
        if not retained.admitted:
            raise self._withheld()
        if retained.default is None:
            raise self._withheld()
        return retained.default

    def _active(self, need: str) -> CovarianceRecord | SaturatedCovariance:
        """The active covariance of a certified point: a view's, else the fit's own."""
        default = self._certified_default(need)
        return default if self._view is None else self._view

    # ---------------------------------------------------------------- reports

    def _affine_point(self) -> AffinePoint | None:
        chart = self._retained.linear_chart
        if chart is not None:
            return chart.point(self._theta())
        precise = self._retained.represented_point
        return None if precise is None else precise.reported(self._retained.sample)

    def _beta(self) -> FloatArray:
        """The reported coefficients ``theta / d / omega``."""
        point = self._affine_point()
        if point is not None:
            return point.high
        return self._retained.sample.order_scale.coefficients(self._theta())

    def coef(self) -> pd.Series[float]:
        """The reported coefficients, by name.

        Returns
        -------
        pandas.Series
            ``beta``, a fresh series named ``estimate`` and indexed by ``term``.

        Raises
        ------
        ConvergenceError
            The point is not finite (status ``nonfinite``), or no point exists: the
            solve stopped before producing a candidate.
        SpecificationError
            A bare linear candidate without its conclusion formed no coefficients.
        """
        if self._fe is not None:
            return self._fe.coef()
        return pd.Series(np.array(self._beta()), index=self._names(), name="estimate")

    def se(self) -> pd.Series[float]:
        """The standard errors of the active covariance, by name.

        The covariance requested at the fit, or that of a view (``with_vcov``).  Zero at
        an exact root with degenerate inference, NaN where a variance is negative; never
        floored.
        """
        if self._fe is not None:
            return self._fe.se()
        record = self._active("a standard error")
        errors = np.array(record.standard_errors)
        return pd.Series(errors, index=self._names(), name="std_error")

    def _reporting_context(self) -> ReportingContext:
        """Snapshot reported coordinates without refit, recovery or influence.

        The active covariance with its reference (normal, or ``t`` with its degrees
        of freedom) and its records; the coefficients are the fit's.
        """
        if self._fe is not None:
            return self._fe._reporting_context()
        record = self._active("a coefficient target")
        chart = self._retained.linear_chart
        precise = self._retained.represented_point
        if chart is not None:
            radius = () if chart.exact_origin is None else chart.exact_origin.radius
        else:
            radius = () if precise is None else precise.reporting_radius
        point = self._affine_point()
        return context_snapshot(
            self._retained.names,
            self._beta(),
            record.reported,
            record.distribution,
            self.estimator.mean.omega,
            point=(ReportingPoint("converged", "converged uncorrected point", "converged uncorrected point")
                   if self._retained.status == "converged" else ReportingPoint(str(self._retained.status))),
            metadata=record.to_dict(),
            exact_beta=() if point is None else point.exact,
            beta_radius=radius,
        )

    def _covariance_projection(self) -> CovarianceProjection | None:
        """Keep the target action at the selected point when covariance terms cancel."""
        if self._fe is not None:
            return None
        chart = self._retained.linear_chart
        precise = self._retained.represented_point
        if (chart is None or chart.normal is None) and (precise is None or precise.basis is None):
            return None
        record = self._active("a coefficient target")
        if not isinstance(record, CovarianceRecord):
            return None
        from powermean.results.log_contrast import projector

        return projector(self._retained, record)

    def _target_influence(self, gradient: FloatArray) -> pd.Series[float]:
        """Apply the gradient before the coefficient influence rows are rounded."""
        retained = self._retained
        chart, influence = retained.linear_chart, retained.influence
        assert chart is not None and chart.normal is not None and influence is not None
        active = influence.units.identifiers
        values, _ = chart.normal.projected(gradient[None, :], active)
        positions = retained.sample.positions[active]
        return pd.Series(values[:, 0], index=pd.Index(positions.tolist(), name="position"))

    def effect(
        self,
        term: str,
        *,
        contrast: tuple[float, float] | None = None,
        level: float = 0.95,
        ci: IntervalKind = "transform",
    ) -> EffectResult:
        """A finite proportional change on the fitted conditional power mean.

        Parameters
        ----------
        term : str
            A standalone direct level regressor. Ambiguous nonlinear/interacted or
            categorical selectors require a full learned-design contrast.
        contrast : tuple of float, optional
            Values (d0, d1); omission means a one-unit change.
        level : float, default 0.95
            Pointwise confidence level using the active covariance's actual reference.
        ci : {"transform", "delta"}, default "transform"
            Transform log-contrast endpoints, or use a delta interval.

        Returns
        -------
        EffectResult
            Detached estimate, SE, interval, order, label, metadata and optional
            on-demand influence from genuinely retained coefficient primitives.
        """
        context = self._reporting_context()
        design = self._retained.design if self._fe is None else self._fe.design
        return effect_result(
            context,
            simple_columns(design),
            term,
            contrast=contrast,
            level=level,
            ci=ci,
            influence_provider=self.influence,
            projection=self._covariance_projection(),
            target_influence=self._precision_influence(),
        )

    def contrast(
        self,
        before: Mapping[str, object],
        after: Mapping[str, object],
        *,
        level: float = 0.95,
        ci: IntervalKind = "transform",
    ) -> ContrastResult:
        """Compare two explicit configurations on the conditional power mean.

        Parameters
        ----------
        before, after : mapping of str to object
            Complete raw RHS regressor rows, with exactly the fitted design's raw
            variable names and scalar values. Fitted categorical coding and
            stateful transforms are replayed. No values are filled or averaged.
            A categorical level outside the fitted encoding is refused, whatever
            the warning filters.
            Extra outcome, fixed-effect, offset or exposure inputs are refused.
            Fixed effects and offsets are held fixed, even if an RHS variable also
            supplies one of those components. No fixed effects need be recovered.
        level : float, default 0.95
            Pointwise confidence level under the active covariance's reference.
        ci : {"transform", "delta"}, default "transform"
            Transform log-contrast endpoints, or use the existing delta policy.

        Returns
        -------
        ContrastResult
            Detached proportional effect expm1((X(after)-X(before))'beta), standard
            error, interval, full coefficient gradient, raw configurations, target
            table and metadata. Optional influence requires retained contributions.
        """
        context = self._reporting_context()
        design = self._retained.design if self._fe is None else self._fe.design
        return contrast_result(
            context,
            design,
            before,
            after,
            level=level,
            ci=ci,
            influence_provider=self.influence,
            projection=self._covariance_projection(),
            target_influence=self._precision_influence(),
        )

    def _precision_influence(self) -> TargetInfluenceProvider | None:
        if self._fe is not None or self._retained.influence is None:
            return None
        chart = self._retained.linear_chart
        return self._target_influence if chart is not None and chart.normal is not None else None

    def effects(
        self,
        terms: Sequence[str] | None = None,
        *,
        level: float = 0.95,
        ci: IntervalKind = "transform",
    ) -> pd.DataFrame:
        """A separate target table, in requested order, using one numeric snapshot.

        Parameters
        ----------
        terms : sequence of str, optional
            Selected standalone direct level regressors. Omission keeps all reported
            coefficients as exp(beta)-1 coordinate transformations, not as full
            regressor changes. Selected ambiguous or omitted regressors are refused.
        level : float, default 0.95
            Pointwise confidence level; rows do not imply simultaneous coverage.
        ci : {"transform", "delta"}, default "transform"
            Interval transformation, as in :meth:`effect`.

        Returns
        -------
        pandas.DataFrame
            Fresh proportional target rows and detached inference/point metadata.
            The ordinary coefficient table remains available through ``tidy()``.
        """
        context = self._reporting_context()
        design = self._retained.design if self._fe is None else self._fe.design
        return effects_table(context, design, terms, level=level, ci=ci)

    def wald(self, r: object, q: object) -> RestrictionResult:
        """Test R beta = q with the active reported point, covariance and reference.

        R is an explicit m by k real matrix in reported coefficient order; q is an
        explicit m-vector. Redundant rows count once: the effective count r is the
        machine-precision rank of R V R' (NumPy's documented matrix_rank rule), shared
        by the generalized inverse. Normal gives chi-square(r); t gives F(r, df) = Q/r
        with the fit's denominator df. The report carries the requested count, the
        independent row count and the reduction. A discrepancy with a component outside
        the covariance range is degenerate with no p-value; exact-zero covariance is
        degenerate; negative or undefined covariance is missing. Empty or inconsistent
        requests refuse.
        """
        return restriction_result(self._reporting_context(), r, q, projection=self._covariance_projection())

    def test(self, expression: str) -> RestrictionResult:
        """Test one affine coefficient equality, for example ``"x1 = x2"``.

        Uses the same restrictions and reference as :meth:`wald`. Identifiers
        name reported coefficients; arithmetic and real constants are allowed.
        Multi-equation strings and Python evaluation are not supported.
        """
        return equality_result(self._reporting_context(), expression, projection=self._covariance_projection())

    def lincom(self, expression: str, *, level: float = 0.95) -> CombinationResult:
        """Report an affine combination, for example ``"x1 + 2*x2"``.

        The detached scalar record has estimate, standard error, statistic,
        p-value, ordinary interval, full gradient, table and active metadata.
        Variance is the full c'Vc; normal/t inference uses the active reference.
        """
        return linear_result(self._reporting_context(), expression, level=level,
                             projection=self._covariance_projection())

    def nlcom(self, expression: str, *, level: float = 0.95) -> CombinationResult:
        """Report smooth coefficient algebra by the analytic delta method.

        Arithmetic and ``exp`` are supported, for example ``"exp(x1 + 2*x2)-1"``.
        Value and full analytic gradient use the reported (possibly corrected)
        coefficients. The active full covariance is used once. Identifiers name
        reported coefficients; arbitrary Python evaluation is never used.
        """
        return nonlinear_result(self._reporting_context(), expression, level=level,
                                projection=self._covariance_projection())

    def with_vcov(
        self, spec: object, *, ssc: object = OMITTED, bread: object = OMITTED
    ) -> Result:
        """A view of the result under another covariance, without a new fit.

        Parameters
        ----------
        spec, ssc, bread
            The request, as :meth:`vcov` takes it.
            On a paired G-PPML result, ``"fixed_shape"`` and
            ``"estimated_shape"`` select the two stored fit-time covariances.

        Returns
        -------
        Result
            A result over the same retained fit whose standard errors, tables,
            summary, effects, contrasts and tests read the requested covariance with
            its reference.  The coefficients, the point, the status and the
            certificate are the fit's: the certificate continues to describe the
            covariance requested at fitting, and nothing is certified again.  A
            fixed-effects result keeps its own views, coefficients and any explicit
            BBP shift at their original points.

        Raises
        ------
        ConvergenceError, SpecificationError
            As :meth:`vcov`.
        """
        self._shape_covariance_request(spec)
        if self._fe is not None:
            fe_keywords(ssc, bread)
            view = Result(self._fe.with_vcov(spec))
            if self.provenance.gppml is not None:
                stage = dict(self.provenance.gppml)
                if view.provenance.covariance is not None:
                    mode = view.provenance.covariance.get("variance_covariance")
                    if mode is not None:
                        stage["variance_covariance"] = mode
                view._record_gppml(stage)
            return view
        default = self._certified_default("a covariance")
        record = answer(self._retained, default, spec, ssc=ssc, bread=bread)
        view = copy.copy(self)
        view._view = record
        view._provenance = view_provenance(self._provenance, record)
        return view

    def _shape_covariance_request(self, spec: object) -> None:
        """Give an explicit availability error for a named G-PPML covariance view."""
        if not isinstance(spec, str) or spec not in ("fixed_shape", "estimated_shape"):
            return
        stage = self.provenance.gppml
        if stage is not None and not stage.get("variance_covariance_available"):
            raise SpecificationError(
                "specification.unsupported_inference",
                {
                    "method": spec,
                    "case": stage.get(
                        "variance_covariance_reason", "no paired G-PPML covariance",
                    ),
                },
            )

    def vcov(
        self, spec: object = None, *, ssc: object = OMITTED, bread: object = OMITTED
    ) -> pd.DataFrame:
        """A covariance of the coefficients on the reported scale, by name.

        Parameters
        ----------
        spec : None, str, mapping or Inference, optional
            ``None`` for the active covariance (the one requested at the fit, or a
            view's); ``"robust"``; ``{"cluster": name}`` for a classification
            retained with the fit; ``{"cluster": "a + b"}`` for several retained
            dimensions, with the optional keys ``"multiway"`` (``"cgm"``, the
            default signed form, or ``"ddg"``) and ``"psd"`` (``"cgm"``,
            ``"fixest"`` or ``"none"``, on a signed multiway request only); the
            exact string of a
            named HC method, ``"HC0"`` to ``"HC5"`` or ``"HC4m"``; or an
            :class:`~powermean.data.specs.Inference` record.
        ssc : str or ConventionValues, optional
            The explicit convention of a named HC method: ``"stata"``, ``"none"``,
            ``"regression"`` or a custom record.  Omitted, the fit's convention in
            force, whose factor a named method never takes and whose reference it
            keeps.  Robust and cluster requests take that convention's factor,
            reference and ``psd`` treatment, with no second scaling; never a
            key of the mapping.
        bread : {"observed", "expected"}, optional
            The bread of a named HC method, ``"robust"`` or a one-way or multiway
            cluster request.  Omitted, the bread of the fit's request for
            ``spec=None`` and the observed bread for any other ``spec``.  A request
            other than the fit's own needs the influence contributions and is
            refused after ``keep_influence=False``.
            :meth:`influence` keeps the observed bread whatever the request.  With
            fixed effects the keyword is refused: a joint fit takes ``"bread"`` as a
            key of the ``spec`` mapping, and cancelled, mixed and WZ-adjusted
            covariances require ``"observed"``.

        Returns
        -------
        pandas.DataFrame
            The covariance, a fresh table whose ``attrs`` record the method, the
            cluster, the factor, ``N``, ``G``, the rank, the diagnostics, the bread,
            the coordinate and the convention; for a named method or a recomputed
            convention also the convention requested and in force with its source,
            the factor's owner, the reference's degrees of freedom and, for a named
            method, the leverage geometry; for a multiway covariance also its form,
            the cluster count of each dimension and the ``psd`` treatment.

        Raises
        ------
        ConvergenceError
            The point is not certified.
        SpecificationError
            A request that is not available (HAC and Conley: a later release), a
            classification that was not retained or has a missing value on the
            estimation sample, ``"psd"`` outside a signed multiway request, a request
            that needs the discarded influence contributions, HC1 with ``N = K``, a
            second correction beside a named method, structural unit leverage.

        Notes
        -----
        A paired G-PPML result accepts ``"fixed_shape"`` and ``"estimated_shape"``
        for the stored fit-time covariances. A matching explicit request keeps
        the selected shape treatment. Requests for a different covariance use
        their ordinary fixed-shape calculation. The table attributes identify
        which calculation supplied the covariance.
        """
        self._shape_covariance_request(spec)
        if self._fe is not None:
            fe_keywords(ssc, bread)
            frame = self._fe.vcov(spec)
        else:
            default = self._certified_default("a covariance")
            if spec is None and not given(ssc) and not given(bread):
                record = default if self._view is None else self._view
            else:
                record = answer(self._retained, default, spec, ssc=ssc, bread=bread)
            frame = covariance.frame(record, self._retained.names)
        stage = self.provenance.gppml
        if stage is not None:
            frame.attrs.setdefault("variance_covariance", "fixed_shape")
            reason = stage.get("variance_covariance_reason")
            if reason is not None:
                frame.attrs["variance_covariance_reason"] = reason
            derivative = stage.get("variance_covariance_pilot_derivative")
            if (
                derivative is not None
                and frame.attrs["variance_covariance"] == "estimated_shape"
            ):
                frame.attrs["variance_covariance_pilot_derivative"] = derivative
        return cite_frame(frame)

    def confint(self, level: float = 0.95) -> pd.DataFrame:
        """The intervals ``beta_j -/+ q se_j`` of the active covariance.

        Parameters
        ----------
        level : float, default 0.95
            The confidence level, strictly between zero and one.

        Returns
        -------
        pandas.DataFrame
            Columns ``lower`` and ``upper``, by name; NaN where the standard error
            is zero or missing.  ``q`` is the quantile of the active
            covariance's reference: normal, or ``t`` with its degrees of freedom.
        """
        if self._fe is not None:
            return cite_frame(self._fe.confint(level))
        table = self.tidy(level)
        frame = table[["conf_low", "conf_high"]].to_numpy(dtype=np.float64)
        return cite_frame(
            pd.DataFrame(frame, index=self._names(), columns=["lower", "upper"])
        )

    def tidy(self, level: float = 0.95) -> pd.DataFrame:
        """One row per coefficient: estimate, standard error, ratio, p-value, interval.

        Parameters
        ----------
        level : float, default 0.95
            The confidence level of the interval.

        Returns
        -------
        pandas.DataFrame
            ``term``, ``estimate``, ``std_error``, ``statistic``, ``p_value``,
            ``conf_low``, ``conf_high`` and ``inference`` (``ok``, ``degenerate`` for
            a zero standard error, whose ratio is undefined, or ``missing``), under
            the active covariance and its reference: normal, or ``t`` with its
            degrees of freedom.
        """
        if self._fe is not None:
            return cite_frame(self._fe.tidy(level))
        quantile = normal_quantile(level)
        record = self._active("an interval")
        estimate = np.array(self._beta())
        errors = np.array(record.standard_errors)
        statistic = np.full(estimate.shape, np.nan)
        usable = np.isfinite(errors) & (errors > 0)
        with np.errstate(over="ignore", invalid="ignore"):
            statistic[usable] = estimate[usable] / errors[usable]
        reference = record.distribution
        if reference.kind == "normal":
            p_values = two_sided_p(statistic)
        else:
            quantile, p_values = t_columns(reference, level, statistic)
        with np.errstate(over="ignore", invalid="ignore"):
            half = np.where(usable, quantile * errors, np.nan)
        lower, upper = estimate-half, estimate+half
        point = self._affine_point()
        if point is not None:
            for j in np.flatnonzero(usable & np.isfinite(half)):
                lower[j] = rounded_coordinate(point.exact[j] - Fraction(half[j]))
                upper[j] = rounded_coordinate(point.exact[j] + Fraction(half[j]))
        status = np.where(usable, "ok", np.where(errors == 0, "degenerate", "missing"))
        table = pd.DataFrame(
            {
                "term": list(self._retained.names),
                "estimate": estimate,
                "std_error": errors,
                "statistic": statistic,
                "p_value": p_values,
                "conf_low": lower,
                "conf_high": upper,
                "inference": status.astype(object),
            }
        )
        return cite_frame(table)

    def summary(self, level: float = 0.95) -> str:
        """Format the fitted point and the active retained inference."""
        record = self.provenance
        success = self.success
        table = None
        beta = None
        if success and (self._fe is not None or record.covariance is not None):
            table = self.tidy(level)
        else:
            normal_quantile(level)
            if self._fe is None:
                theta = self._retained.theta
                if theta is not None and np.isfinite(theta).all():
                    beta = self.coef()
        notes = []
        check = record.convergence or {}
        inference_failure = check.get("inference_failure")
        if inference_failure is None and self._fe is None:
            inference_failure = self._retained.inference_failure
        if inference_failure:
            notes.append(f"Inference unavailable ({inference_failure}).")
        if self._indefinite_root():
            notes.append("The selected root has indefinite curvature.")
        bias = record.options.get("bias_correction")
        if isinstance(bias, Mapping) and bias.get("reason"):
            notes.append(f"Bias correction unavailable ({bias['reason']}).")
        return render(
            record,
            self.sample,
            table,
            level,
            outcome=str(record.formula["outcome"]),
            convergence=convergence_text(record, success),
            beta=beta,
            notes=tuple(notes),
        )

    def influence(self, *, unit: InfluenceUnit = "sampling") -> pd.DataFrame:
        """The coefficient influences ``A s_u`` on the reported scale.

        For G-PPML these are the final mean-stage influences with variance held
        fixed. The estimated-shape covariance also uses the other stage scores.

        Parameters
        ----------
        unit : {"sampling", "row"}, default "sampling"
            ``"sampling"``: one row per sampling unit of the system, which is the row
            except after cancellation, where it is the cancelled group (index
            ``group``, in the order of first appearance of the groups).  ``"row"``:
            one row per row whatever the system; after cancellation, the row terms
            ``(B_i - Bbar_g) rho_i`` mapped by the same ``A``, indexed by original
            position, whose sums within a cancelled group are the group rows.

        Returns
        -------
        pandas.DataFrame
            One row per row of positive weight, indexed by its original position
            (``position``), one column per coefficient: the contribution of the row
            to the first-order change of ``beta`` (sum normalization); frequency
            weights give one row per stored row.  After cancellation, one row per
            cancelled group unless ``unit="row"``; the rows are those of the
            admitted uncorrected root, also after a coefficient correction.

        Raises
        ------
        ConvergenceError
            The point did not pass the requested admission checks.
        SpecificationError
            The influence contributions were discarded (``keep_influence=False``), a
            bare linear candidate has no certificate, or ``unit`` is neither value.
        """
        by_row = choice("unit", unit, INFLUENCE_UNITS) == "row"
        if self._fe is not None:
            table = self._fe.influence_rows() if by_row else self._fe.influence()
            if self.provenance.gppml is not None:
                table.attrs["variance_covariance"] = "fixed_shape"
            return cite_frame(table)
        self._certified_default("an influence")
        retained = self._retained
        influence = retained.observed_influence
        if influence is None:
            raise SpecificationError(
                "specification.influence_discarded", {"request": "the influences"}
            )
        rows = covariance.influences(influence, retained.sample.order_scale)
        positions = retained.sample.positions[influence.units.identifiers]
        table = pd.DataFrame(
            np.array(rows),
            index=pd.Index(positions.tolist(), name="position"),
            columns=self._names(),
        )
        if self.provenance.gppml is not None:
            table.attrs["variance_covariance"] = "fixed_shape"
        return cite_frame(table)

    def fixef(self) -> dict[str, pd.Series[float]]:
        """The normalized absorbed fixed effects per block on the reported scale."""
        if self._fe is not None:
            return self._fe.fixef()
        raise SpecificationError(
            "specification.invalid_value",
            {
                "argument": "fixef",
                "value": "no fixed effects",
                "valid": "a fitted model with absorbed fixed effects",
            },
        )

    # ------------------------------------------------------------- prediction

    @overload
    def predict(
        self, data: pd.DataFrame | None = None, *,
        type: Literal[
            "power_mean", "expected_outcome", "raw_outcome", "residual"
        ] = "power_mean",
    ) -> pd.Series[float]: ...

    @overload
    def predict(
        self, data: pd.DataFrame | None = None, *, type: Literal["fixed_effects"],
    ) -> dict[str, pd.Series[float]]: ...

    def predict(
        self, data: pd.DataFrame | None = None, **options: Unpack[PredictionOptions]
    ) -> Prediction:
        """Predict power means, raw outcomes, fixed-effect levels, or residuals.

        Nonlinear fixed-effect fits calibrate the combined index to the original
        response for ``type="expected_outcome"``, holding the reported slopes fixed.
        ``type="raw_outcome"`` is an alias.
        Without fixed effects both mean views evaluate the fitted mean formula.
        Log OLS exponentiates its linear fitted index for both mean views.
        """
        if self._fe is not None:
            return self._fe.predict(data, **options)
        kind = prediction_kind(options)
        prediction.prediction_data(data, kind)
        if kind == "fixed_effects":
            return self.fixef()
        retained = self._retained
        if retained.estimator.route == "linear" and retained.status is None:
            raise self._linear_refusal("a prediction")
        if not retained.admitted:
            raise self._withheld()
        point = self._affine_point()
        beta = self._beta() if point is None else point.high
        sample = retained.sample
        precise = retained.represented_point
        if kind == "residual" and precise is not None:
            from powermean.systems.joint import JointEvaluation, JointReplay

            evaluation = retained.evaluation
            assert isinstance(evaluation, (JointEvaluation, JointReplay))
            residual = response_residuals(sample, evaluation, precise, self.estimator.variance)
            return prediction.residual_values(residual, self._sample.labels, sample.omega)
        if kind == "residual" and (retained.linear_offset_resolved or retained.linear_chart is not None):
            residual = retained.original_residual
            if residual is None:
                evaluation = retained.evaluation
                assert evaluation is not None
                residual = evaluation.residual
            return prediction.residual_series(
                np.zeros_like(residual), residual, self._sample.labels, 0.0
            )
        if kind == "residual":
            omega = retained.estimator.mean.omega
            with np.errstate(over="raise", invalid="raise"):
                index = prediction.slope_index(sample.data.design, beta) + sample.data.offset
                q = index if omega == 0 else index * omega
            return prediction.residual_series(
                q, sample.problem.response, self._sample.labels, omega
            )
        precise_log = retained.linear_offset_resolved or point is not None
        raw_exposure = precise_log and retained.columns.exposure is not None
        if data is None:
            matrix = sample.data.design
            offset = sample.data.offset if not raw_exposure else sample.data.exposure
            assert offset is not None
            index: pd.Index[Any] = self._sample.labels
        else:
            if not isinstance(data, pd.DataFrame):
                raise TypeError("data must be a pandas DataFrame")
            matrix = prediction.replayed_matrix(retained.design, data)
            columns, names = retained.design.columns, sample.data.column_names
            if len(names) != len(columns):  # a collinear regressor was omitted
                matrix = matrix[:, [columns.index(name) for name in names]]
            offset = self._prediction_offset(data, raw_exposure=raw_exposure)
            index = _owned_index(data.index)
        if precise_log:
            from powermean.model.log_affine import fitted_means

            fitted = fitted_means(
                matrix, np.zeros_like(offset) if raw_exposure else offset, beta, point=point,
                exposure=offset if raw_exposure else None,
            )
        else:
            fitted = prediction.power_mean(matrix, beta, offset)
        if kind == "raw_outcome":
            return prediction.raw_outcome_values(
                fitted, index, counterfactual=data is not None,
            )
        series = pd.Series(fitted, index=index, name=kind)
        series.attrs["label"] = naming.prediction_label(retained.estimator.mean.omega)
        series.attrs["omega"] = retained.estimator.mean.omega
        return series

    def _prediction_offset(self, data: pd.DataFrame, *, raw_exposure: bool = False) -> FloatArray:
        """The raw offset of the prediction rows: a column read, or an expression."""
        retained = self._retained
        columns = retained.columns
        design = retained.offset_design
        if design is not None:
            return prediction.expression_offset(
                design, data, exposure=columns.exposure is not None, raw_exposure=raw_exposure,
            )
        return prediction.offset_of(
            data, offset=columns.offset, exposure=columns.exposure, raw_exposure=raw_exposure,
        )
