"""Result backends for joint absorbed fixed-effects and selected-cancellation fits."""

from __future__ import annotations

import copy
import importlib
from collections.abc import Mapping
from dataclasses import asdict
from typing import Unpack, cast

import numpy as np
import pandas as pd

from powermean._prepare.compose import _owned_index
from powermean.data.inference_requests import (
    ClusterRequest,
    HCRequest,
)
from powermean.effects.targets import ReportingContext, ReportingPoint
from powermean.errors import ConvergenceError
from powermean.inference.cancelled_hc import note_short_groups
from powermean.inference.convention import ClusterCodes
from powermean.inference.wz_binding import WZSource
from powermean.interface.fe_joint_result import exact_count_domain
from powermean.interface.fe_result_backends import (
    CancelledState,
    FEView,
    _bind_cancelled_cluster_codes,
    _fe_summary_lines,
    _parse_vcov_spec_for_absorbed,
    _target_reporting_context,
    _tidy_frame,
    _vcov_frame_from_retained,
    default_announcement,
    saturated_fe,
)
from powermean.results import citations, naming, prediction
from powermean.results.cancelled_recovery import cancelled_effect, cancelled_index
from powermean.results.fe_helpers import (
    normal_quantile,
)
from powermean.results.fe_sample import FESampleView
from powermean.results.indefinite import indefinite, note
from powermean.results.owned import owned_array
from powermean.results.prediction import Prediction, PredictionOptions, prediction_kind
from powermean.results.provenance import (
    IMPLEMENTATION,
    Provenance,
    _frozen,
    carried_files,
    versions,
)
from powermean.results.retained_hc import RetainedHC
from powermean.results.retained_hc import (
    retained_request as compute_retained_request,
)
from powermean.results.retained_hc_records import HCInferenceRequest
from powermean.results.retained_inference import (
    InferenceRequest as RetainedInferenceRequest,
)
from powermean.results.retained_inference import (
    RetainedInference,
)
from powermean.results.saturated import SaturatedCovariance
from powermean.results.summary import (
    WIDTH,
    _table,
)
from powermean.results.wz_bias import WZBias
from powermean.results.wz_inference import cancelled_wz
from powermean.solve.cancelled_records import CancelledCertificate


class CancelledResultBackend:
    """Backend adapting a selected-cancellation fit to the public ``Result``."""

    def __init__(self, view: FEView, state: CancelledState) -> None:
        """Bind the authentic retained state to owned normal-call views."""
        # A named HC covariance requested with the fit is the fit's reported scale.
        self._inference_override: (
            RetainedInference | RetainedHC | SaturatedCovariance | None
        ) = state.envelope.initial_hc
        estimator = view.estimator
        order_sample = view.order_sample
        input_labels = view.input_labels
        columns = view.columns
        subset_missing = view.subset_missing
        parts = view.parts
        design = view.design
        offset_design = view.offset_design
        solver_options = view.solver_options
        fit_vcov_spec = view.fit_vcov_spec
        requested_start = view.requested_start
        envelope = state.envelope
        dependence = state.dependence
        grouping = state.grouping
        controls = state.controls
        self.envelope = envelope
        self.dependence = dependence
        self.grouping = grouping
        self.estimator = estimator
        self.order_sample = order_sample
        self.input_labels = _owned_index(input_labels)
        self.columns = columns
        self.subset_missing = int(subset_missing)
        self.parts = parts
        self.design = design
        self.offset_design = offset_design
        self.solver_options = solver_options
        self.controls = controls
        self.requested_absorbed_options = state.requested_absorbed_options
        self._bias = state.bias_correction
        self._announce_defaults = view.announce_defaults
        self.fit_vcov_spec = fit_vcov_spec
        self.requested_start = (
            None if requested_start is None else owned_array(requested_start)
        )
        walked = state.walked
        self._sample_view = FESampleView(
            order_sample if walked is None else walked[0],
            self.input_labels,
            columns,
            subset_missing,
            dependence=dependence.retained_names,
            outcome_snapshot=None if walked is None else walked[1],
            cancelled_envelope=envelope,
        )
        self.status = envelope.status
        # A certified fit whose certificate decided it saturated (results.saturated)
        # answers each covariance request that parses and binds with a missing record
        # and its note; its certificate formed no initial scale.
        self._saturated = envelope.accepted and envelope.certificate.saturated
        if self._saturated:
            init_vcov, _, init_bread = self.fit_vcov_spec
            self._inference_override = self._saturated_answer(init_vcov, init_bread)
        self._provenance = self._build_provenance()

    def _saturated_answer(self, fe_vcov: object, bread: str) -> SaturatedCovariance:
        """The missing covariance of a request on this saturated fit, with its note."""
        return saturated_fe(
            fe_vcov,
            bread,
            self._sample_view.count,
            len(self.envelope.slope_names),
            cancelled=self.envelope.cancelled_name,
        )

    @property
    def certified(self) -> bool:
        """Return the certified from the actual retained state, detached outward."""
        return bool(self.envelope.accepted)

    def _indefinite_root(self) -> bool:
        """Whether the certified root's curvature is not positive definite."""
        return indefinite(self.certified, self.envelope.score_metric)

    @property
    def certificate(self) -> CancelledCertificate:
        """Return the certificate from the actual retained state, detached outward."""
        return self.envelope.certificate

    @property
    def sample(self) -> FESampleView:
        """Return the sample from the actual retained state, detached outward."""
        return self._sample_view

    @property
    def provenance(self) -> Provenance:
        """Return the provenance from the actual retained state, detached outward."""
        return self._provenance

    def _names(self) -> pd.Index[str]:
        return pd.Index(list(self.envelope.slope_names), name="term")

    def _withheld(self) -> ConvergenceError:
        cert = self.certificate
        last_state: object = cert
        if self.envelope.attempts is not None:
            last_state = self.envelope.attempts
        elif self.envelope.tau1_result is not None:
            last_state = self.envelope.tau1_result
        elif len(self.envelope.root_stages) > 0:
            last_state = self.envelope.root_stages
        return ConvergenceError(
            "convergence.not_certified",
            status=self.status,
            last_state=last_state,
            certificate=cert,
        )

    def coef(self) -> pd.Series[float]:
        """Return the reported point; certification stays at the uncorrected root.

        A fit refused as ``no_finite_root`` reports no point, as on the joint route
        (owner's rulings 70 and 71): its last iterate lies on a recession direction.
        """
        if not self.envelope.has_evaluated_point or self.status == "no_finite_root":
            raise self._withheld()
        if self._bias is not None and not self.certified:
            raise self._withheld()
        try:
            beta = (
                self.envelope.coef()
                if self._bias is None
                else self._bias.coefficients()
            )
        except FloatingPointError as exc:
            raise self._withheld() from exc
        if not np.isfinite(beta).all():
            raise self._withheld()
        return pd.Series(
            np.array(beta, dtype=np.float64, copy=True),
            index=self._names(),
            name="estimate",
        )

    def se(self) -> pd.Series[float]:
        """Return the se from the actual retained state, detached outward."""
        if not self.certified:
            raise self._withheld()
        return pd.Series(
            np.array(
                self.envelope.se()
                if self._inference_override is None
                else self._inference_override.standard_errors,
                dtype=np.float64,
                copy=True,
            ),
            index=self._names(),
            name="std_error",
        )

    def _initial_scale(
        self,
    ) -> RetainedInference | RetainedHC | SaturatedCovariance | None:
        """Read the view covariance; the original fit certificate stays intact."""
        return (
            self.envelope.initial_scale
            if self._inference_override is None
            else self._inference_override
        )

    def _reporting_context(self) -> ReportingContext:
        """Bind actual BBP/WZ beta and the active first-order root covariance once."""
        if not self.certified:
            raise self._withheld()
        record = self._initial_scale()
        if record is None:
            raise self._withheld()
        coefficient_point = (
            "certified uncorrected root"
            if self._bias is None
            else f"{self._bias.label} corrected reported coefficients"
        )
        return _target_reporting_context(
            self.envelope.slope_names,
            np.asarray(self.coef().to_numpy(), dtype=np.float64),
            record,
            self.estimator.mean.omega,
            ReportingPoint(self.status, coefficient_point),
        )

    def vcov(self, spec: object = None) -> pd.DataFrame:
        """Return detached covariance from the retained uncorrected state."""
        record = self._inference(spec)
        return _vcov_frame_from_retained(record, self.envelope.slope_names)

    def with_vcov(self, spec: object) -> CancelledResultBackend:
        """Return a covariance view without refitting or changing certification."""
        record = self._inference(spec)
        result = copy.copy(self)
        result._inference_override = record
        result._provenance = result._build_provenance()
        return result

    def _inference(
        self, spec: object = None
    ) -> RetainedInference | RetainedHC | SaturatedCovariance:
        """Return the vcov from the actual retained state, detached outward."""
        if not self.certified:
            raise self._withheld()
        _init_vcov, init_ssc, init_bread = self.fit_vcov_spec
        if spec is None:
            scale = self._initial_scale()
            if scale is None:
                raise self._withheld()
            return scale

        fe_vcov, ssc_val, bread_val = _parse_vcov_spec_for_absorbed(
            spec, init_ssc, init_bread
        )
        # A cancelled fit is never log-OLS: the count option is refused, as at the fit.
        exact_count_domain(ssc_val, 1.0)
        if self._saturated:
            if isinstance(fe_vcov, ClusterRequest):
                _bind_cancelled_cluster_codes(
                    self.envelope, self.dependence, self.grouping, fe_vcov
                )
            return self._saturated_answer(fe_vcov, bread_val)
        structure = self.envelope.geometry.structure
        name = self.envelope.cancelled_name
        if isinstance(fe_vcov, HCRequest):
            hc_req = HCInferenceRequest.from_hc_request(
                fe_vcov,
                ssc=ssc_val,
                bread=bread_val,
            )
            found = compute_retained_request(self.envelope, hc_req)
            note_short_groups(structure, name, fe_vcov.method, stacklevel=4)
            return found

        if fe_vcov == "cluster_cancelled":
            default_c = ClusterCodes(
                self.envelope.cancelled_name,
                self.envelope.geometry.structure.cancel_codes,
            )
            inf_req = RetainedInferenceRequest(
                "cluster",
                (default_c,),
                ssc_val,
                bread_val,
            )
        elif isinstance(fe_vcov, ClusterRequest):
            clusters = _bind_cancelled_cluster_codes(
                self.envelope, self.dependence, self.grouping, fe_vcov
            )
            inf_req = RetainedInferenceRequest.from_cluster_request(
                fe_vcov,
                clusters,
                ssc=ssc_val,
                bread=bread_val,
            )
        else:
            inf_req = RetainedInferenceRequest(
                "robust",
                (),
                ssc_val,
                bread_val,
            )

        if inf_req.adjustment == "wz":
            return cancelled_wz(
                self.envelope,
                inf_req,
                WZSource(
                    self.parts.fixed_effects,
                    self.grouping,
                    tuple(self.input_labels.take(self.order_sample.positions).tolist()),
                ),
                self.requested_absorbed_options,
            )
        answer = compute_retained_request(self.envelope, inf_req)
        if inf_req.kind == "robust" and not inf_req.clusters:
            note_short_groups(structure, name, "robust", stacklevel=4)
        return answer

    def tidy(self, level: float = 0.95) -> pd.DataFrame:
        """Return the tidy from the actual retained state, detached outward."""
        normal_quantile(level)
        if not self.certified:
            raise self._withheld()
        scale = self._initial_scale()
        if scale is None:
            raise self._withheld()
        table = _tidy_frame(
            self.envelope.slope_names,
            self._bias.coefficients()
            if self._bias is not None
            else self.envelope.coef(),
            self.envelope.se()
            if self._inference_override is None
            else self._inference_override.standard_errors,
            level,
            scale.reference
            if type(scale) is SaturatedCovariance
            else cast("RetainedInference | RetainedHC", scale).applied.reference,
        )
        if self._bias is not None:
            assert self._bias.point is not None
            table["uncorrected"] = self._bias.point.uncorrected.view()
            table["bias"] = self._bias.point.bias.view()
            table.attrs["coefficient_point"] = (
                f"{self._bias.label} corrected reported coefficients"
            )
            table.attrs["covariance_point"] = "certified uncorrected root"
        return table

    def confint(self, level: float = 0.95) -> pd.DataFrame:
        """Return the confint from the actual retained state, detached outward."""
        table = self.tidy(level)
        if len(table) == 0:
            return pd.DataFrame(
                np.empty((0, 2), dtype=np.float64),
                index=self._names(),
                columns=["lower", "upper"],
            )
        arr = table[["conf_low", "conf_high"]].to_numpy(dtype=np.float64)
        return pd.DataFrame(arr, index=self._names(), columns=["lower", "upper"])

    def influence(self) -> pd.DataFrame:
        """Return the influence from the actual retained state, detached outward."""
        if not self.certified:
            raise self._withheld()
        inf_arr = self.envelope.influence(rows=False)
        return pd.DataFrame(
            np.array(inf_arr, dtype=np.float64, copy=True),
            index=pd.Index(range(inf_arr.shape[0]), name="group"),
            columns=self._names(),
        )

    def influence_rows(self) -> pd.DataFrame:
        """Return the original-row influence terms, formed on request."""
        if not self.certified:
            raise self._withheld()
        module = importlib.import_module("powermean.results.cancelled_rows")
        return cast(
            "pd.DataFrame", module.influence_frame(self.envelope, self._names())
        )

    def fixef(self) -> dict[str, pd.Series[float]]:
        """Return retained and recovered cancelled effects at one coherent point."""
        if not self.certified:
            raise self._withheld()
        block_map = {b.name: b for b in self.grouping.blocks}
        ret_eff = (
            self.envelope.retained_effects()
            if self._bias is None or isinstance(self._bias, WZBias)
            else self._bias.retained_effects()
        )
        sizes = self.envelope.geometry.structure.block_sizes
        out: dict[str, pd.Series[float]] = {}
        offset = 0
        for r_name, b_size in zip(self.envelope.retained_names, sizes, strict=True):
            block = block_map[r_name]
            vals = np.array(
                ret_eff[offset : offset + b_size], dtype=np.float64, copy=True
            )
            offset += b_size
            out[r_name] = pd.Series(
                vals,
                index=pd.Index(
                    list(block.levels),
                    dtype=object,
                    name=r_name,
                    tupleize_cols=False,
                ),
                name=r_name,
            )
            if isinstance(self._bias, WZBias):
                out[r_name].attrs.update(
                    evaluation_point="original uncorrected estimating root",
                    nuisance_correction="not_supplied",
                )
            elif self._bias is not None:
                out[r_name].attrs.update(
                    point="BBP algebraic shift under the original T normalization",
                    certificate_point="uncorrected estimating root",
                    incidental_effect_consistency="not asserted",
                )
        out[self.envelope.cancelled_name] = cancelled_effect(
            self.order_sample, self.envelope, self._bias
        )
        return {name: out[name] for name in self.envelope.block_order}

    def predict(
        self,
        data: pd.DataFrame | None = None,
        **options: Unpack[PredictionOptions],
    ) -> Prediction:
        """Predict from one stored point and its ex-post cancelled scale."""
        kind = prediction_kind(options)
        prediction.prediction_data(data, kind)
        if not self.certified:
            raise self._withheld()
        if kind == "fixed_effects":
            return self.fixef()
        sample, labels = self.order_sample, self._sample_view.labels
        matrix = None
        if data is not None:
            prediction.check_fitted_groups(
                data,
                labels,
                (
                    (names, block.levels, block.codes)
                    for names, block in zip(
                        self.parts.fixed_effects, self.grouping.blocks, strict=True
                    )
                ),
            )
            matrix = prediction.replayed_matrix(self.design, data)
        q, zero = cancelled_index(sample, self.envelope, self._bias)
        boundary = bool(zero.any())
        rows = prediction.retained_rows(sample.positions, self._sample_view.positions)
        if matrix is not None:
            beta = self.coef()
            if isinstance(self._bias, WZBias):
                beta = pd.Series(self.envelope.coef(), index=beta.index)
            q = prediction.counterfactual_index(
                matrix,
                self.design.columns,
                beta,
                sample.data.design[rows],
                sample.data.column_names,
                q=q,
                omega=sample.omega,
                zero=zero if boundary else None,
            )
        if kind == "residual":
            series = prediction.residual_series(
                q,
                sample.problem.response[rows],
                labels,
                sample.omega,
                boundary=boundary,
            )
        else:
            series = prediction.fitted_series(
                q,
                labels,
                sample.omega,
                boundary=boundary,
                counterfactual=data is not None,
            )
        series.attrs.update(
            fe_recovery="cancelled_group_scale",
            zero_boundary_rows=tuple(np.flatnonzero(zero).tolist()),
            evaluation_point=(
                "original uncorrected estimating root"
                if self._bias is None or isinstance(self._bias, WZBias)
                else "BBP reporting point postestimation"
            ),
        )
        if isinstance(self._bias, WZBias):
            series.attrs["nuisance_correction"] = "not_supplied"
        return series

    def _clusters_on_cancelled(self) -> bool:
        """Whether the active covariance is the cluster on the cancelled groups."""
        active = (
            self._inference_override
            if self._inference_override is not None
            else self._initial_scale()
        )
        request = getattr(active, "request", None)
        clusters: tuple[ClusterCodes, ...] = tuple(getattr(request, "clusters", ()))
        return (
            getattr(request, "kind", None) == "cluster"
            and getattr(request, "adjustment", None) != "wz"
            and len(clusters) == 1
            and clusters[0].name == self.envelope.cancelled_name
            and np.array_equal(
                clusters[0].codes, self.envelope.geometry.structure.cancel_codes
            )
        )

    def summary(self, level: float = 0.95) -> str:
        """Render actual sample, formulation, coverage and retained inference."""
        normal_quantile(level)
        effects_line, observations_line, coverage_line = _fe_summary_lines(
            self.estimator,
            cast(Mapping[str, int], self.provenance.sample["counts"]),
            self.sample.nobs,
            self.provenance.coverage,
        )
        lines = [
            "powermean",
            "=" * WIDTH,
            naming.estimator_name(self.estimator),
            effects_line,
            observations_line,
            f"Status: {self.status}; certified: {self.certified}",
            coverage_line,
        ]
        if self.certified:
            table = self.tidy(level)
            if self._bias is not None:
                lines.append(
                    f"{self._bias.label}-corrected reported coefficients; "
                    "certificate and first-order "
                    "inference at the uncorrected estimating root."
                )
                lines.append(table[["uncorrected", "bias", "estimate"]].to_string())
            lines.extend(_table(table, level))
            if self._indefinite_root():
                lines.append(note(self.status))
            scale = self._initial_scale()
            if type(scale) is SaturatedCovariance:
                lines.append(f"Note: {scale.note}")
            elif self._clusters_on_cancelled():
                lines.append(
                    f"Note: SEs cluster on `{self.envelope.cancelled_name}` "
                    "(BBP Prop. 7); vcov='robust' is observation-level."
                )
        else:
            lines.append("Inference withheld: the retained solution is not certified.")
            if self._bias is not None:
                lines.append(
                    f"{self._bias.label} correction withheld: "
                    "no certified uncorrected root."
                )
        if self._announce_defaults:
            lines.append(
                default_announcement(
                    self.envelope.cancelled_name,
                    None if self._bias is None else self._bias.label,
                )
            )
        return "\n".join(lines)

    def _build_provenance(self) -> Provenance:
        cov_label = naming.coverage(self.estimator)
        root_opts = self.envelope.root_options
        opts_dict = {
            "controls": asdict(self.controls),
            "solver_options": self.solver_options.to_dict(),
            "cancel": self.envelope.cancelled_name,
            "route": self.envelope.route,
            "root_selection": self.envelope.root_selection,
            "root_options": (None if root_opts is None else root_opts.to_dict()),
            "requested_absorbed_options": self.requested_absorbed_options.to_dict(),
            "absorbed": (
                self.requested_absorbed_options.absorbed
                if self.envelope.route == "absorbed_tau1"
                else None
            ),
            "absorbed_options": (
                self.requested_absorbed_options.to_dict()
                if self.envelope.route == "absorbed_tau1"
                else None
            ),
        }
        if self._bias is not None:
            opts_dict["bias_correction"] = self._bias.to_dict()
        cov_dict: Mapping[str, object] | None = None
        scale = self._initial_scale()
        if self.certified and scale is not None:
            vcov_df = _vcov_frame_from_retained(
                scale,
                self.envelope.slope_names,
            )
            cov_dict = _frozen({str(k): v for k, v in vcov_df.attrs.items()})
        sample_rec = _frozen(
            {
                "fingerprint": self._sample_view.fingerprint,
                "nobs": self._sample_view.nobs,
                "count": self._sample_view.count,
                "effective_n": self._sample_view.effective_n,
                "counts": dict(self._sample_view.counts),
                "missing": dict(self._sample_view.missing),
                "subset_missing": self.subset_missing,
                "positive_only": self._sample_view.positive_only,
                "conditioned": self._sample_view.conditioned,
                "weight_kind": self._sample_view.weight_kind,
                "weights_column": self.columns.weights,
                "offset_column": self.columns.offset,
                "exposure_column": self.columns.exposure,
                "offset_expression": self.offset_design is not None,
                "retained_classifications": self._sample_view.cluster_names,
                "cancelled": self.envelope.cancelled_name,
                "retained_fixed_effects": self.envelope.retained_names,
                "n_groups": self.envelope.count,
                "omitted_slopes": self.envelope.omitted_slopes,
            }
        )
        formula_rec = _frozen(
            {
                "terms": tuple((term, tuple(cols)) for term, cols in self.design.terms),
                "variables": tuple(self.design.variables),
                "formulaic": self.design.formulaic_version,
                "names": self.envelope.slope_names,
                "fixed_effects": tuple(
                    "^".join(term) for term in self.parts.fixed_effects
                ),
            }
        )
        req_start = (
            None
            if self.requested_start is None
            else _frozen(
                {
                    "coefficients": tuple(self.requested_start.tolist()),
                    "coordinates": "reported",
                }
            )
        )
        trace_rec = _frozen(
            {
                "route": self.envelope.route,
                "root_selection": self.envelope.root_selection,
                "continuation_used": self.envelope.continuation_used,
                "n_root_stages": len(self.envelope.root_stages),
                "has_evaluated_point": self.envelope.has_evaluated_point,
            }
        )
        return Provenance(
            versions=versions(),
            implementation=IMPLEMENTATION,
            solver=f"newton ({self.envelope.route})",
            carried_files=carried_files(None),
            options=_frozen(opts_dict),
            trace=trace_rec,
            linear=None,
            status=self.status,
            level=self.envelope.level,
            certified=self.certified,
            degenerate=bool(scale is not None and np.any(scale.standard_errors == 0)),
            coverage=_frozen({"label": cov_label.label, "basis": cov_label.basis}),
            estimator=_frozen(self.estimator.to_dict()),
            sample=sample_rec,
            formula=formula_rec,
            covariance=cov_dict,
            references=citations.references(self.estimator),
            requested_start=req_start,
            failure=None
            if self.certified
            else _frozen(
                {
                    "status": self.status,
                    "no_point": not self.envelope.has_evaluated_point,
                    "native_message": None
                    if self.envelope.tau1_result is None
                    else self.envelope.tau1_result.message,
                    # Ruling 71, tau = 2 (solve.cancelled_existence); None elsewhere.
                    "existence": self.envelope.existence,
                }
            ),
        )
