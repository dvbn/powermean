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
    _parse_vcov_spec_for_absorbed,
    _target_reporting_context,
    _tidy_frame,
    _vcov_attrs_from_retained,
    _vcov_frame_from_retained,
    saturated_fe,
)
from powermean.model.order import IndexArray
from powermean.results import citations, naming, prediction
from powermean.results.cancelled_bias import CancelledBias
from powermean.results.cancelled_recovery import cancelled_effect
from powermean.results.fe_helpers import (
    normal_quantile,
)
from powermean.results.fe_sample import FESampleView
from powermean.results.indefinite import indefinite
from powermean.results.outcome_recovery import (
    CalibratedIndex,
    RecoveredIndex,
    RecoveryStart,
    calibrate_index,
    calibration_base,
    order_one_poisson,
    original_log_index,
)
from powermean.results.owned import owned_array
from powermean.results.prediction import (
    Prediction,
    PredictionKind,
    PredictionOptions,
    prediction_kind,
)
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
        ) = state.cell_active or state.envelope.initial_hc
        self._cell_raw = state.cell_raw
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
        self._raw_index = CalibratedIndex()
        self._working_index = (
            self._raw_index if order_sample.omega == 1.0 else CalibratedIndex()
        )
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
        self._saturated = envelope.accepted and envelope.saturated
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
    def success(self) -> bool:
        """Whether the requested policy admitted the point and its inference."""
        return self.envelope.accepted

    @property
    def certified(self) -> bool:
        """Return the certified from the actual retained state, detached outward."""
        return self.envelope.certified

    def _indefinite_root(self) -> bool:
        """Whether the certified root's curvature is not positive definite."""
        return indefinite(self.certified, self.envelope.score_metric)

    @property
    def certificate(self) -> CancelledCertificate | None:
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
        if self.envelope.convergence is not None:
            return self.envelope.convergence_error()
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
        if self._bias is not None and not self.envelope.accepted:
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
        if not self.envelope.accepted:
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
        if not self.envelope.accepted:
            raise self._withheld()
        record = self._initial_scale()
        if record is None:
            raise self._withheld()
        covariance_point = self.envelope.uncorrected_label
        coefficient_point = (
            covariance_point
            if self._bias is None
            else f"{self._bias.label} corrected reported coefficients"
        )
        return _target_reporting_context(
            self.envelope.slope_names,
            np.asarray(self.coef().to_numpy(), dtype=np.float64),
            record,
            self.estimator.mean.omega,
            ReportingPoint(self.status, coefficient_point, covariance_point),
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
        if not self.envelope.accepted:
            raise self._withheld()
        if isinstance(spec, str) and spec == "cell_raw" and self._cell_raw is not None:
            return self._cell_raw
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
        if not self.envelope.accepted:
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
            table.attrs["covariance_point"] = self.envelope.uncorrected_label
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
        if not self.envelope.accepted:
            raise self._withheld()
        inf_arr = self.envelope.influence(rows=False)
        return pd.DataFrame(
            np.array(inf_arr, dtype=np.float64, copy=True),
            index=pd.Index(range(inf_arr.shape[0]), name="group"),
            columns=self._names(),
        )

    def influence_rows(self) -> pd.DataFrame:
        """Return the original-row influence terms, formed on request."""
        if not self.envelope.accepted:
            raise self._withheld()
        module = importlib.import_module("powermean.results.cancelled_rows")
        return cast(
            "pd.DataFrame", module.influence_frame(self.envelope, self._names())
        )

    def fixef(self) -> dict[str, pd.Series[float]]:
        """Return retained and recovered cancelled effects at one coherent point."""
        if not self.envelope.accepted:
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
        cancelled = cancelled_effect(
            self.order_sample, self.envelope, self._bias
        )
        if order_one_poisson(self.estimator.mean.omega, self.estimator.variance):
            cancelled.attrs["prediction_point"] = "separate PPML calibration"
        else:
            cancelled.attrs["prediction_point"] = "separate fitted-variance calibration"
        out[self.envelope.cancelled_name] = cancelled
        return {name: out[name] for name in self.envelope.block_order}

    def predict(
        self,
        data: pd.DataFrame | None = None,
        **options: Unpack[PredictionOptions],
    ) -> Prediction:
        """Predict on the requested scale using the fitted variance."""
        kind = prediction_kind(options)
        prediction.prediction_data(data, kind)
        if not self.envelope.accepted:
            raise self._withheld()
        if kind == "fixed_effects":
            return self.fixef()
        return self._predict_calibrated(data, kind)

    def _poisson_bridge_index(self) -> np.ndarray | None:
        """Read the admitted original-order bridge only when it covers every row."""
        envelope = self.envelope
        bridge = envelope._tau1_result
        if (
            bridge is None
            or bridge.candidate is None
            or envelope._accounting.n_rows_in_all_zero_groups
            or bridge.bridge_rows != envelope.n_rows
            or bridge.candidate.sample.count != envelope.n_rows
        ):
            return None
        # The bridge builds its input from increasing outer positions and the
        # coordinator can only restrict that order. All groups and rows survived.
        candidate = bridge.candidate
        final = candidate.attempts[candidate.retained].final
        if final is None or not final.complete or final.alarm is not None:
            return None
        return None if final.point is None else final.point.index

    def _prediction_seed_effects(
        self, *, working: bool,
    ) -> tuple[np.ndarray | None, ...] | None:
        """Read saved retained effects at the reporting point on the target scale."""
        envelope = self.envelope
        geometry = envelope.geometry
        if not envelope.retained_names:
            return None
        structure = geometry.structure
        if not np.array_equal(structure.positions, self.grouping.positions):
            return None
        if isinstance(self._bias, CancelledBias):
            coordinates = self._bias.retained_effects()
            corrected = True
        else:
            corrected = False
            try:
                coordinates = geometry.expand(envelope.identified_point)[
                    geometry.n_slopes_full :
                ]
            except FloatingPointError:
                return None
        grouping = {block.name: block for block in self.grouping.blocks}
        retained: dict[str, np.ndarray] = {}
        omega = self.order_sample.omega
        left = 0
        for name, labels, size in zip(
            envelope.retained_names, structure.retained_levels, structure.block_sizes,
            strict=True,
        ):
            right = left + size
            block = grouping.get(name)
            if block is not None and block.levels == labels:
                alpha = coordinates[left:right]
                try:
                    if corrected and working:
                        with np.errstate(over="raise", invalid="raise"):
                            alpha = alpha * omega
                    elif not corrected and not working:
                        alpha = original_log_index(alpha, omega)
                    retained[name] = alpha
                except FloatingPointError:
                    pass  # This block needs a new grouped start on the target scale.
            left = right
        if not retained:
            return None
        return tuple(retained.get(block.name) for block in self.grouping.blocks)

    def _predict_calibrated(
        self, data: pd.DataFrame | None, kind: PredictionKind
    ) -> pd.Series[float]:
        """Calibrate the full original FE design at the reported cancelled slopes."""
        sample, labels = self.order_sample, self._sample_view.labels
        raw = kind == "raw_outcome"
        working = not raw and sample.omega != 1.0
        omega = sample.omega if working else 1.0
        cache = self._raw_index if raw else self._working_index
        rows = (
            prediction.retained_rows(sample.positions, self._sample_view.positions)
            if data is not None or kind == "residual" else None
        )
        matrix = None
        counterfactual = None
        if data is not None:
            assert rows is not None
            prediction.check_fitted_groups(
                data, labels,
                (
                    (names, block.levels, block.codes)
                    for names, block in zip(
                        self.parts.fixed_effects, self.grouping.blocks, strict=True
                    )
                    if any(name in data for name in names)
                ),
            )
            matrix = prediction.replayed_matrix(self.design, data)
            counterfactual = self.coef(), sample.data.design[rows]
        index = self._prediction_index(
            cache, rows, working=working, counterfactual=counterfactual,
        )
        if counterfactual is not None:
            assert matrix is not None
            beta, original = counterfactual
            index = prediction.counterfactual_index(
                matrix, self.design.columns, beta, original,
                sample.data.column_names, q=index, omega=omega,
            )
        if raw:
            series = prediction.raw_outcome_series(
                index, labels, counterfactual=data is not None,
            )
        elif kind == "residual":
            assert rows is not None
            series = prediction.residual_series(
                index, sample.problem.response[rows], labels, omega,
            )
        else:
            series = prediction.fitted_series(
                index, labels, omega, counterfactual=data is not None,
            )
        recovered = cache.result
        if recovered is None:
            series.attrs["fe_recovery"] = "fitted_poisson_bridge"
        else:
            series.attrs.update(
                fe_recovery="fixed_slope_profile",
                calibration=asdict(recovered.audit),
            )
        if isinstance(self._bias, WZBias):
            series.attrs["nuisance_correction"] = "not_supplied"
        elif self._bias is not None:
            series.attrs["evaluation_point"] = "BBP reporting point postestimation"
        else:
            series.attrs["evaluation_point"] = "original uncorrected estimating root"
        return series

    def _prediction_index(
        self,
        cache: CalibratedIndex,
        rows: slice | IndexArray | None,
        *,
        working: bool,
        counterfactual: tuple[pd.Series[float], np.ndarray] | None,
    ) -> np.ndarray:
        """Reuse the matched bridge or cache one bounded solve for the target."""
        if (index := cache.index) is not None:
            return index
        sample = self.order_sample
        index = self._poisson_bridge_index()
        changed_target = not working and sample.omega != 1.0
        delta = None
        if self._bias is not None and index is not None:
            adjustment = self._bias.coefficients() - self.envelope.coef()
            if np.any(adjustment):
                delta = adjustment
        if index is not None and not changed_target and delta is None:
            return index

        def recover() -> RecoveredIndex:
            origin = index
            if origin is not None and changed_target:
                origin = original_log_index(origin, sample.omega)
            if origin is None:
                companion = self._raw_index if working else self._working_index
                saved = companion.index if companion is not cache else None
                if saved is not None:
                    # Both caches hold the same selected slopes and ordered rows.
                    # Scale the complete predictor once; the new target still
                    # requires its own original-equation check.
                    try:
                        with np.errstate(over="raise", invalid="raise"):
                            origin = (
                                saved * sample.omega if working
                                else original_log_index(saved, sample.omega)
                            )
                    except FloatingPointError:
                        # This complete index cannot seed the requested scale.
                        pass
            kept = rows if rows is not None else prediction.retained_rows(
                sample.positions, self._sample_view.positions,
            )
            beta, original = None, None
            if origin is None or delta is not None:
                beta, original = (
                    counterfactual if counterfactual is not None
                    else (self.coef(), sample.data.design[kept])
                )
            base = calibration_base(
                sample, kept, origin, beta=beta, original=original,
                delta=delta, working=working,
            )
            held = None
            start: RecoveryStart
            if origin is None:
                held = self._prediction_seed_effects(working=working)
                start = "grouped_means" if held is None else "retained_effects"
            else:
                start = "retained_index"
            return calibrate_index(
                sample, self.grouping, kept, base,
                variance=self.estimator.variance,
                controls=self.requested_absorbed_options,
                start=start,
                working=working,
                retained_effects=held,
            )

        return cache.get(recover)

    def _build_provenance(self) -> Provenance:
        cov_label = naming.coverage(
            self.estimator,
            certification="full"
            if self.envelope.convergence is None
            else "convergence",
        )
        root_opts = self.envelope.root_options
        opts_dict = {
            "controls": asdict(self.controls),
            "sample_analysis": self.controls.sample_analysis,
            "certification": "full"
            if self.envelope.convergence is None
            else "convergence",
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
        if self.envelope.accepted and scale is not None:
            cov_dict = _frozen(_vcov_attrs_from_retained(scale))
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
                "outcome": self.parts.outcome,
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
                "n_root_stages": len(self.envelope._root_stages),
                "recovered_relative_se_uncertainty": (
                    self.envelope.precision_uncertainty
                ),
                "has_evaluated_point": self.envelope.has_evaluated_point,
                "iterations": self.envelope.iterations,
            }
        )
        check = self.envelope.convergence
        return Provenance(
            convergence=None
            if check is None
            else _frozen(
                {
                    **asdict(check),
                    "accepted": check.accepted,
                    "message": check.message,
                    **(
                        {"inference_failure": self.envelope._failure}
                        if check.accepted and self.envelope._failure
                        else {}
                    ),
                }
            ),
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
            if self.envelope.accepted
            else _frozen(
                {
                    "status": self.status,
                    "failure_reason": self.envelope._failure or None,
                    "no_point": not self.envelope.has_evaluated_point,
                    "native_message": None
                    if self.envelope.tau1_result is None
                    else self.envelope.tau1_result.message,
                    # Ruling 71, tau = 2 (solve.cancelled_existence); None elsewhere.
                    "existence": self.envelope.existence,
                }
            ),
        )
