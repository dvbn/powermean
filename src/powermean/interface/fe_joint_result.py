"""Result backends for joint absorbed fixed-effects and selected-cancellation fits."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Unpack, cast

import numpy as np
import pandas as pd

from powermean import messages
from powermean._prepare.compose import _owned_index
from powermean.data.inference_conventions import ConventionValues
from powermean.data.inference_requests import (
    ClusterRequest,
    HCRequest,
)
from powermean.data.raw import _object_array
from powermean.data.request_values import OMITTED, Omitted
from powermean.data.specs import Inference
from powermean.effects.targets import ReportingContext, ReportingPoint
from powermean.errors import ConvergenceError, SpecificationError
from powermean.fe.certificate_coordinates import (
    _apply_reporting_rows,
    _canonical_reporting_effects,
)
from powermean.fe.connectivity import Components
from powermean.fe.groups import Grouping, encode_block
from powermean.inference.absorbed_linear import rank_formed
from powermean.inference.fit_scale import unusable_errors
from powermean.inference.ssc import resolve_convention
from powermean.interface.fe_bias import wz_formula_intercept
from powermean.interface.fe_options import (
    FEBread,
    FEVcovRequest,
)
from powermean.interface.fe_result_backends import (
    AbsorbedState,
    FEView,
    _bind_absorbed_cluster_codes,
    _parse_vcov_spec_for_absorbed,
    _target_reporting_context,
    _tidy_frame,
    _vcov_attrs_from_retained,
    _vcov_frame_from_retained,
    saturated_fe,
)
from powermean.interface.retained_result import RetainedAbsorbedResult
from powermean.model.order_scale import OrderScale
from powermean.model.variance import FloatArray
from powermean.results import citations, naming, prediction
from powermean.results.absorbed_geometry_records import _OperationalBasisSnapshot
from powermean.results.absorbed_groupings import RetainedGroupingSnapshot
from powermean.results.absorbed_history import RetainedIolsWork
from powermean.results.absorbed_owned import RetainedCertificateSnapshot
from powermean.results.absorbed_retained import RetainedAbsorbedEnvelope
from powermean.results.fe_helpers import (
    detached_record,
    normal_quantile,
)
from powermean.results.fe_sample import FESampleView
from powermean.results.indefinite import indefinite
from powermean.results.joint_bias import JointBias
from powermean.results.outcome_recovery import (
    CalibratedIndex,
    RecoveredIndex,
    calibrate_index,
    calibration_base,
    joint_groups,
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
    absorbed_saturated,
)
from powermean.results.saturated import SaturatedCovariance
from powermean.results.wz_inference import joint_wz
from powermean.solve.absorbed_direction import (
    IndexPoint,
    _move_normalization_anchor,
    normalize,
    recover_index,
)
from powermean.solve.absorbed_scale_details import owned_record
from powermean.solve.iols.options import IolsOptions

if TYPE_CHECKING:
    from powermean.inference.gppml_covariance import GPPMLCovariance

def exact_count_domain(ssc: object, omega: float) -> None:
    """Refuse ``absorbed_count="exact"`` beside fixed-effect log-OLS (ruling 80).

    The other fixed-effect routes keep their own count, which this option does not
    choose; it is refused for them rather than ignored.
    """
    if (
        omega != 0
        and isinstance(ssc, ConventionValues)
        and ssc.absorbed_count == "exact"
    ):
        raise SpecificationError(
            "specification.unsupported_inference",
            {
                "method": 'ssc absorbed_count="exact"',
                "case": "this fit with fixed effects (fixed-effect log-OLS only)",
            },
        )


def _unusable_covariance(
    cert: RetainedCertificateSnapshot | None, names: tuple[str, ...]
) -> str | None:
    """Name the failed coefficients when unusable uncertainty is the sole cause."""
    if (
        cert is None
        or cert.strict != ("coefficient",)
        or cert.secondary != ("coefficient",)
        or cert.point.sample.active_names != names
    ):
        return None
    check = cert.coefficients
    if check is None or check.passed.shape != (len(names),):
        return None
    failed = np.flatnonzero(~check.passed)
    if not failed.size:
        return None
    errors = check.standard_errors[failed]
    corrections = check.corrections[failed]
    unusable = (~np.isfinite(errors) | (errors < 0)) | (
        (errors == 0) & (corrections != 0)
    )
    if not (np.isfinite(corrections) & unusable).all():
        return None
    return messages.format_keys(names[int(i)] for i in failed)


def _reporting_effects(
    result: RetainedAbsorbedResult,
    grouping: RetainedGroupingSnapshot,
    effects: tuple[FloatArray, ...],
) -> tuple[FloatArray, ...]:
    topology = result.sample.topology
    assert topology is not None
    order = sorted(range(len(effects)), key=lambda block: -effects[block].size)
    parts = topology._components
    if order[0]:
        effects = _move_normalization_anchor(parts, effects, order[0])
    if topology.rank.exact is not None:
        return effects
    if order == list(range(len(effects))):
        certificate = result.envelope._certificate_data()
        basis = certificate.basis if certificate is not None else None
        if basis is None and (convergence := getattr(result, "convergence", None)) is not None:
            basis = convergence.basis
        if isinstance(basis, _OperationalBasisSnapshot):
            return _apply_reporting_rows(
                basis.columns, basis.operational.factors, effects
            )
    return _canonical_effects(grouping, parts, effects, order)


def _canonical_effects(
    grouping: Grouping | RetainedGroupingSnapshot,
    parts: Components,
    effects: tuple[FloatArray, ...],
    order: list[int],
) -> tuple[FloatArray, ...]:
    """The existing reporting basis, shared with retained light effect values."""
    identity = order == list(range(len(effects)))
    if isinstance(grouping, Grouping) and identity:
        canonical, canonical_parts = grouping, parts
    else:
        canonical = Grouping(
            tuple(
                grouping.blocks[i] if isinstance(grouping, Grouping) else encode_block(
                    grouping.blocks[i].codes, name=grouping.blocks[i].name,
                )
                for i in order
            ),
            grouping.positions,
        )
        canonical_parts = replace(
            parts,
            of_levels=tuple(parts.of_levels[i] for i in order),
            level_counts=tuple(parts.level_counts[i] for i in order),
        )
    found = _canonical_reporting_effects(
        canonical, canonical_parts, tuple(effects[i] for i in order)
    )
    return tuple(found[i] for i in np.argsort(order))


class AbsorbedResultBackend:
    """Backend adapting a joint absorbed fixed-effects fit to the public ``Result``."""

    def __init__(self, view: FEView, state: AbsorbedState) -> None:
        """Bind the authentic retained state to owned normal-call views."""
        self._inference_override: (
            RetainedInference | RetainedHC | SaturatedCovariance | None
        ) = state.cell_active
        self._gppml_covariance, self._gppml_estimated_shape = (
            state.gppml_covariance, state.gppml_covariance is not None,
        )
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
        retained_result = state.retained_result
        initial_inference = state.initial_inference
        unsolved_outcome = state.unsolved_outcome
        start_failure = state.start_failure
        status = state.status
        absorbed_options = state.absorbed_options
        organization = state.organization
        self.retained_result = retained_result
        self.initial_inference: (
            RetainedInference | RetainedHC | SaturatedCovariance | None
        ) = initial_inference
        self.unsolved_outcome = unsolved_outcome
        self.start_failure = start_failure
        self._linear_check = state.linear_check
        self.certification = state.certification
        self.status = status
        self.estimator = estimator
        self.order_sample = order_sample
        self.input_labels = _owned_index(input_labels)
        self.columns = columns
        self.subset_missing = int(subset_missing)
        self.parts = parts
        self.design = design
        self.offset_design = offset_design
        self.solver_options = solver_options
        self.absorbed_options = absorbed_options
        self.organization = organization
        self._iols_options = state.iols_options
        self._solver_failure = state.solver_failure
        self._iols_effects: tuple[FloatArray, ...] | None = None
        self.operation = state.operation
        self.root_options = state.root_options
        self.max_dense_bytes = state.max_dense_bytes
        self._bias = state.bias_correction
        self._raw_index = CalibratedIndex()
        self._working_index = (
            CalibratedIndex()
            if self._bias is not None and order_sample.omega != 1.0
            else self._raw_index
        )
        self._existence, self._sample_analysis = state.existence, state.sample_analysis
        self.fit_vcov_spec = owned_record(fit_vcov_spec)
        self.requested_start = (
            None if requested_start is None else owned_array(requested_start)
        )
        self._sample_view = FESampleView(
            order_sample,
            self.input_labels,
            columns,
            subset_missing,
            dependence=(
                ()
                if retained_result is None or retained_result.dependence is None
                else retained_result.dependence.retained_names
            ),
            fe_snapshot=(None if retained_result is None else retained_result.sample),
            outcome_snapshot=unsolved_outcome,
        )
        # A fit decided saturated (results.saturated) answers each covariance request
        # that parses and binds with a missing record and its note. On the nonlinear
        # routes its certificate decides it (and formed no scale for an initial
        # record); fixed-effect log-OLS holds no certificate: its route decides it
        # (state).
        self._saturated = (
            self.success
            and retained_result is not None
            and not retained_result.empty
            and (state.saturated or absorbed_saturated(retained_result.envelope))
        )
        if self._saturated:
            init_vcov, _, init_bread = self.fit_vcov_spec
            self.initial_inference = self._saturated_answer(init_vcov, init_bread)
        self._unusable_linear: tuple[str, ...] = ()
        if (
            self.certification == "convergence" and self.organization == "linear"
            and initial_inference is not None and not self._saturated
        ):
            indices = unusable_errors(initial_inference.standard_errors,
                undefined=isinstance(initial_inference, RetainedHC) and bool(initial_inference.hc.undefined))
            self._unusable_linear = tuple(self._sample_view.column_names[i] for i in indices)
            if indices:
                self.status = "solver_error"
        self._provenance = self._build_provenance()

    def _saturated_answer(self, fe_vcov: object, bread: str) -> SaturatedCovariance:
        """The missing covariance of a request on this saturated fit, with its note."""
        names = self._sample_view.column_names
        return saturated_fe(fe_vcov, bread, self._sample_view.count, len(names))

    @property
    def certified(self) -> bool:
        """Return the certified from the actual retained state, detached outward."""
        return (
            self.certification == "full"
            and self.retained_result is not None
            and bool(self.retained_result.accepted)
            and self.status in ("verified", "verified_secondary")
        )

    @property
    def success(self) -> bool:
        """Whether the actual selected point met the requested admission policy."""
        retained = self.retained_result
        if self.organization == "linear":
            return (
                retained is not None and retained.accepted
                and (self.status == "verified" if self.certification == "full" else
                     self.status == "converged" and self._linear_check is not None
                     and self._linear_check.accepted)
            )
        if self.certification == "full":
            return self.certified
        if retained is None or self.status != "converged":
            return False
        check = retained.convergence
        return check is not None and check.accepted and check.status == self.status

    def _uncorrected_label(self) -> str:
        if self.organization == "linear":
            return "absorbed least-squares estimate"
        return "certified uncorrected root" if self.certified else "converged uncorrected root"

    def _indefinite_root(self) -> bool:
        """Whether the certified root's curvature is not positive definite (ruling 78).

        Read from the retained certificate's record, its compact form when it is kept
        compact, without materializing it.
        """
        if not self.certified or self.retained_result is None:
            return False
        envelope = self.retained_result.envelope
        found = RetainedAbsorbedEnvelope._certificate_data(envelope)
        record = envelope.certificate if found is None else found
        return record is not None and indefinite(True, record.score_metric)

    @property
    def certificate(self) -> RetainedCertificateSnapshot | None:
        """Return the certificate from the actual retained state, detached outward."""
        if self.retained_result is None:
            return None
        return detached_record(self.retained_result.certificate)

    @property
    def sample(self) -> FESampleView:
        """Return the sample from the actual retained state, detached outward."""
        return self._sample_view

    @property
    def provenance(self) -> Provenance:
        """Return the provenance from the actual retained state, detached outward."""
        return self._provenance

    def _names(self) -> pd.Index[str]:
        return pd.Index(list(self._sample_view.column_names), name="term")

    def _withheld(self) -> ConvergenceError:
        cert = self.certificate
        if isinstance(self._bias, JointBias) and self._bias.error is not None:
            return ConvergenceError(
                "convergence.inference_failed",
                {"reason": self._bias.error},
                status=self.status,
                last_state=self._bias.to_dict(),
                certificate=cert,
            )
        last_state: object = cert
        if self.retained_result is not None:
            if self.retained_result.history.final is not None:
                last_state = self.retained_result.history.final
            elif self.retained_result.selected_point is not None:
                last_state = self.retained_result.selected_point
        elif self.unsolved_outcome is not None:
            last_state = self.unsolved_outcome
        elif self.start_failure is not None:
            last_state = replace(self.start_failure)
        if self.certification == "convergence":
            current = None if self.retained_result is None else self.retained_result.convergence
            unusable = self._unusable_linear if current is None else current.unusable_coefficients
            if unusable:
                return ConvergenceError(
                    "convergence.unusable_covariance",
                    {"coefficients": messages.format_keys(unusable)},
                    status=self.status, last_state=detached_record(last_state), certificate=None,
                )
            if self._linear_check is not None and self.status == "equation_check_failed":
                identifier, reason = "convergence.equation_check_failed", self._linear_check.message
            elif current is not None and current.inference_error:
                identifier, reason = "convergence.inference_failed", current.inference_error
            elif current is not None and self.status == "equation_check_failed":
                identifier, reason = "convergence.equation_check_failed", current.check.message
                if last_state is None:
                    last_state = current.check
            else:
                identifier = "convergence.not_converged"
                reason = (
                    current.check.message if current is not None else
                    self._solver_failure or self.status
                )
            return ConvergenceError(
                identifier, {"reason": reason}, status=self.status,
                last_state=detached_record(last_state), certificate=None,
            )
        coefficients = (
            _unusable_covariance(cert, self._sample_view.column_names)
            if self.status == "native_stop"
            else None
        )
        return ConvergenceError(
            (
                "convergence.not_certified"
                if coefficients is None
                else "convergence.unusable_covariance"
            ),
            None if coefficients is None else {"coefficients": coefficients},
            status=self.status,
            last_state=detached_record(last_state),
            certificate=cert,
        )

    def coef(self) -> pd.Series[float]:
        """Return the coef from the actual retained state, detached outward."""
        if self.retained_result is None or self.retained_result.selected_point is None:
            raise self._withheld()
        if self._bias is not None and not self.success:
            raise self._withheld()
        beta = (
            self.retained_result.coef()
            if self._bias is None
            else self._bias.coefficients()
        )
        if not np.isfinite(beta).all():
            raise self._withheld()
        return pd.Series(
            np.array(beta, dtype=np.float64, copy=True),
            index=self._names(),
            name="estimate",
        )

    def se(self) -> pd.Series[float]:
        """Return the se from the actual retained state, detached outward."""
        if not self.success or self.retained_result is None:
            raise self._withheld()
        if self.retained_result.empty:
            return pd.Series(
                np.empty(0, dtype=np.float64),
                index=self._names(),
                name="std_error",
            )
        record = self._reported_inference()
        if record is None:
            raise self._withheld()
        return pd.Series(
            np.array(
                self._standard_errors(record),
                dtype=np.float64,
                copy=True,
            ),
            index=self._names(),
            name="std_error",
        )

    def _reported_inference(
        self,
    ) -> RetainedInference | RetainedHC | SaturatedCovariance | None:
        """Read this view's covariance while retaining the original fit cache."""
        return (
            self.initial_inference
            if self._inference_override is None
            else self._inference_override
        )

    def _standard_errors(
        self, record: RetainedInference | RetainedHC | SaturatedCovariance,
    ) -> FloatArray:
        adjustment = self._reporting_adjustment(record)
        if adjustment is not None:
            return adjustment.standard_errors
        return record.standard_errors

    def _reporting_adjustment(
        self, record: RetainedInference | RetainedHC | SaturatedCovariance,
        spec: object = None,
    ) -> GPPMLCovariance | None:
        """Apply the selected shape treatment to its matching fit-time covariance."""
        active = self._gppml_estimated_shape
        if isinstance(spec, str) and spec in ("fixed_shape", "estimated_shape"):
            active = spec == "estimated_shape"
        return (
            self._gppml_covariance if active and record is self.initial_inference else None
        )

    def _reporting_context(self) -> ReportingContext:
        """Bind the reported point and cached active covariance without new work."""
        if not self.success or self.retained_result is None:
            raise self._withheld()
        record = self._reported_inference()
        if record is None:
            raise self._withheld()
        covariance_point = self._uncorrected_label()
        coefficient_point = (
            covariance_point
            if self._bias is None
            else f"{self._bias.label} corrected reported coefficients"
        )
        return _target_reporting_context(
            self._sample_view.column_names,
            np.asarray(self.coef().to_numpy(), dtype=np.float64),
            record,
            self.estimator.mean.omega,
            ReportingPoint(self.status, coefficient_point, covariance_point),
            gppml_covariance=self._reporting_adjustment(record),
        )

    def _matches_initial(
        self,
        fe_vcov: FEVcovRequest,
        ssc_val: str | ConventionValues | Omitted,
        bread_val: FEBread,
    ) -> bool:
        init_vcov, init_ssc, init_bread = self.fit_vcov_spec
        if fe_vcov != init_vcov or bread_val != init_bread:
            return False
        if isinstance(ssc_val, Omitted) or ssc_val == init_ssc:
            return True
        if self._gppml_covariance is None or not isinstance(
            self.initial_inference, RetainedInference
        ):
            return False
        fitted = self.initial_inference.applied.convention
        requested = resolve_convention(ssc_val)
        return (requested.values, requested.origin) == (fitted.values, fitted.origin)

    def vcov(self, spec: object = None) -> pd.DataFrame:
        """Return detached covariance from the retained uncorrected state."""
        record = self._inference(spec)
        if isinstance(record, pd.DataFrame):
            return record
        chosen = self._reporting_adjustment(record, spec)
        frame = _vcov_frame_from_retained(
            record, self._sample_view.column_names,
            covariance=None if chosen is None else chosen.covariance,
        )
        frame.attrs.update(self._count_fields(record))
        if self._gppml_covariance is not None:
            frame.attrs["variance_covariance"] = (
                "estimated_shape" if chosen is not None else "fixed_shape"
            )
        if chosen is not None:
            frame.attrs["diagnostics"] = chosen.diagnostics
        return frame

    def with_vcov(self, spec: object) -> AbsorbedResultBackend:
        """Return a covariance view without refitting or changing certification."""
        record = self._inference(spec)
        if isinstance(record, pd.DataFrame):
            raise SpecificationError(
                "specification.unsupported_inference",
                {"method": "with_vcov", "case": "an empty slope result"},
            )
        result = copy.copy(self)
        result._inference_override = record
        if (
            self._gppml_covariance is not None
            and isinstance(spec, str) and spec in ("fixed_shape", "estimated_shape")
        ):
            result._gppml_estimated_shape = spec == "estimated_shape"
        if self._gppml_covariance is not None and record is self.initial_inference:
            if (
                record is self._reported_inference()
                and result._gppml_estimated_shape == self._gppml_estimated_shape
            ):
                return result
            result._provenance = replace(
                self._provenance,
                covariance=result._covariance_record(record),
                degenerate=bool(np.any(result._standard_errors(record) == 0)),
            )
        else:
            result._provenance = result._build_provenance()
        return result

    def _inference(
        self, spec: object = None
    ) -> RetainedInference | RetainedHC | SaturatedCovariance | pd.DataFrame:
        """Return the vcov from the actual retained state, detached outward."""
        if not self.success or self.retained_result is None:
            raise self._withheld()
        shape_view = (
            self._gppml_covariance is not None and isinstance(spec, str)
            and spec in ("fixed_shape", "estimated_shape")
        )
        if shape_view:
            spec = None
        if isinstance(spec, str) and spec == "cell_raw" and self._cell_raw is not None:
            return self._cell_raw
        init_vcov, init_ssc, init_bread = self.fit_vcov_spec
        if spec is None and self._inference_override is not None and not shape_view:
            return self._inference_override
        if spec is None:
            fe_vcov, ssc_val, bread_val = init_vcov, init_ssc, init_bread
            is_initial = True
        else:
            default_bread = (
                spec.bread
                if self._gppml_covariance is not None and isinstance(spec, Inference)
                else init_bread
            )
            fe_vcov, ssc_val, bread_val = _parse_vcov_spec_for_absorbed(
                spec, OMITTED, default_bread
            )
            if self.organization != "linear":
                exact_count_domain(ssc_val, 1.0)
            is_initial = self._matches_initial(fe_vcov, ssc_val, bread_val)

        if (
            self.organization == "iols"
            and isinstance(fe_vcov, ClusterRequest)
            and fe_vcov.adjustment == "wz"
        ):
            raise SpecificationError(
                "specification.unimplemented",
                {"feature": "FE-IOLS with fixed-effect bias corrections"},
            )

        if self.retained_result.empty:
            if not is_initial and not self.retained_result.keep_influence:
                raise SpecificationError(
                    "specification.influence_discarded",
                    {"request": "a covariance other than the fit's"},
                )
            idx = self._names()
            empty_df = pd.DataFrame(
                np.empty((0, 0), dtype=np.float64), index=idx, columns=idx.copy()
            )
            empty_df.attrs["method"] = (
                fe_vcov.method
                if isinstance(fe_vcov, HCRequest)
                else ("cluster" if isinstance(fe_vcov, ClusterRequest) else "robust")
            )
            empty_df.attrs["bread"] = bread_val
            empty_df.attrs["coordinate"] = "reported"
            return empty_df

        if self._saturated:
            if spec is None:
                assert self.initial_inference is not None
                return self.initial_inference
            if isinstance(fe_vcov, ClusterRequest):
                _bind_absorbed_cluster_codes(self.retained_result, fe_vcov)
            return self._saturated_answer(fe_vcov, bread_val)

        if is_initial and self.initial_inference is not None:
            return self.initial_inference

        if isinstance(fe_vcov, HCRequest):
            hc_req = HCInferenceRequest.from_hc_request(
                fe_vcov,
                ssc=ssc_val,
                bread=bread_val,
            )
            return compute_retained_request(self.retained_result.envelope, hc_req)

        if isinstance(fe_vcov, ClusterRequest):
            clusters = _bind_absorbed_cluster_codes(self.retained_result, fe_vcov)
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
            return joint_wz(
                self.retained_result.envelope,
                inf_req,
                self.parts.fixed_effects,
                self.absorbed_options,
                self.solver_options,
                formula_intercept=wz_formula_intercept(self.design),
                max_dense_bytes=self.max_dense_bytes,
            )
        return compute_retained_request(self.retained_result.envelope, inf_req)

    def tidy(self, level: float = 0.95) -> pd.DataFrame:
        """Return the tidy from the actual retained state, detached outward."""
        normal_quantile(level)
        if not self.success or self.retained_result is None:
            raise self._withheld()
        names = self._sample_view.column_names
        if self.retained_result.empty:
            return _tidy_frame(
                names,
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                level,
                None,
            )
        record = self._reported_inference()
        if record is None:
            raise self._withheld()
        beta = (
            self.retained_result.coef()
            if self._bias is None
            else self._bias.coefficients()
        )
        errors = self._standard_errors(record)
        ref = (
            record.reference
            if type(record) is SaturatedCovariance
            else cast("RetainedInference | RetainedHC", record).applied.reference
        )
        table = _tidy_frame(names, beta, errors, level, ref)
        if self._bias is not None:
            assert self._bias.point is not None
            table["uncorrected"] = self._bias.point.uncorrected.view()
            table["bias"] = self._bias.point.bias.view()
            table.attrs["coefficient_point"] = (
                f"{self._bias.label} corrected reported coefficients"
            )
            table.attrs["covariance_point"] = self._uncorrected_label()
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
        if not self.success or self.retained_result is None:
            raise self._withheld()
        if not self.retained_result.keep_influence:
            raise SpecificationError(
                "specification.influence_discarded",
                {"request": "influence"},
            )
        pos = self.retained_result.sample.positions
        if self.retained_result.empty:
            return pd.DataFrame(
                np.empty((pos.size, 0), dtype=np.float64),
                index=pd.Index(pos.tolist(), name="position"),
                columns=self._names(),
            )
        psi_theta = self.retained_result.envelope.influence()
        if psi_theta is None:
            raise SpecificationError(
                "specification.influence_discarded",
                {"request": "influence"},
            )
        order_scale = self.retained_result.order
        assert order_scale is not None
        rows = order_scale.influences(psi_theta)
        return pd.DataFrame(
            np.array(rows, dtype=np.float64, copy=True),
            index=pd.Index(pos.tolist(), name="position"),
            columns=self._names(),
        )

    def influence_rows(self) -> pd.DataFrame:
        """Return the influence by row: the sampling units of a joint system."""
        return self.influence()

    def fixef(self) -> dict[str, pd.Series[float]]:
        """Return normalized absorbed fixed effects per block on the reported scale."""
        if (
            not self.success
            or self.retained_result is None
            or self.retained_result.selected_point is None
        ):
            raise self._withheld()
        point = self.retained_result.selected_point
        sample = self.retained_result.sample
        grouping = sample.grouping
        if grouping is None:
            raise self._withheld()
        norm_effects = self._iols_effects if point.kind == "iols" else point.normalized_effects
        if norm_effects is None:
            raw_effects = point.raw_effects
            if raw_effects is None and point.kind != "iols":
                raise self._withheld()
            rebuilt = Grouping(
                tuple(
                    encode_block(
                        _object_array(block.levels)[block.codes],
                        name=block.name,
                    )
                    for block in grouping.blocks
                ),
                grouping.positions,
            )
            if raw_effects is None:
                assert point.inner is not None
                recovered = recover_index(
                    rebuilt, sample._data.weight_values,
                    IndexPoint(point._theta, point._base, point._q),
                    tolerance=point.inner.tolerance, max_sweeps=point.inner.max_sweeps,
                    acceleration=point.inner.acceleration,
                )
                if recovered.normalization is None or not recovered.complete:
                    raise ConvergenceError(
                        "convergence.not_converged", {"reason": recovered.reason},
                        status="solver_error", last_state=detached_record(recovered),
                    )
                norm_effects = recovered.normalization.effects
            else:
                norm_effects = normalize(rebuilt, raw_effects).effects
        if point.kind != "iols" or self._iols_effects is None:
            norm_effects = _reporting_effects(self.retained_result, grouping, norm_effects)
            if point.kind == "iols":
                self._iols_effects = norm_effects
        omega = self.estimator.mean.omega
        out: dict[str, pd.Series[float]] = {}
        for block, eff in zip(grouping.blocks, norm_effects, strict=True):
            scale = OrderScale(omega, np.ones(eff.size, dtype=np.float64))
            scaled = scale.coefficients(eff)
            out[block.name] = pd.Series(
                np.array(scaled, dtype=np.float64, copy=True),
                index=pd.Index(
                    list(block.levels),
                    dtype=object,
                    name=block.name,
                    tupleize_cols=False,
                ),
                name=block.name,
            )
            if self._bias is not None:
                out[block.name].attrs["evaluation_point"] = (
                    "original uncorrected estimating root"
                )
                out[block.name].attrs["nuisance_correction"] = "not_supplied"
        return out

    def predict(
        self,
        data: pd.DataFrame | None = None,
        **options: Unpack[PredictionOptions],
    ) -> Prediction:
        """Predict on the requested scale at the selected slopes."""
        kind = prediction_kind(options)
        prediction.prediction_data(data, kind)
        if (
            not self.success
            or self.retained_result is None
            or self.retained_result.selected_point is None
        ):
            raise self._withheld()
        if kind == "fixed_effects":
            return self.fixef()
        if kind == "raw_outcome" or self._bias is not None:
            return self._predict_calibrated(data, kind)
        q = self.retained_result.selected_point.q
        omega = self.estimator.mean.omega
        sample, labels = self.order_sample, self._sample_view.labels
        rows = (
            prediction.retained_rows(sample.positions, self._sample_view.positions)
            if data is not None or kind == "residual"
            else slice(None)
        )
        if data is not None:
            grouping = self.retained_result.sample.grouping
            assert grouping is not None
            prediction.check_fitted_groups(
                data,
                labels,
                (
                    (names, block.levels, block.codes)
                    for names, block in zip(
                        self.parts.fixed_effects, grouping.blocks, strict=True
                    )
                ),
            )
            beta = pd.Series(self.retained_result.coef(), index=self._names())
            q = prediction.counterfactual_index(
                prediction.replayed_matrix(self.design, data),
                self.design.columns,
                beta,
                sample.data.design[rows],
                sample.data.column_names,
                q=q,
                omega=omega,
            )
        if kind == "residual":
            series = prediction.residual_series(
                q, sample.problem.response[rows], labels, omega
            )
        else:
            series = prediction.fitted_series(
                q, labels, omega, counterfactual=data is not None
            )
        return series

    def _predict_calibrated(
        self, data: pd.DataFrame | None, kind: PredictionKind
    ) -> pd.Series[float]:
        """Hold the reported slopes fixed and recover only changed nonlinear points."""
        retained = self.retained_result
        assert retained is not None
        assert retained.selected_point is not None
        sample, labels = self.order_sample, self._sample_view.labels
        raw = kind == "raw_outcome"
        working = not raw and sample.omega != 1.0
        omega = sample.omega if working else 1.0
        cache = self._raw_index if raw else self._working_index
        index = cache.index
        delta = None
        changed_target = raw and sample.omega not in (0.0, 1.0)
        needs_recovery = False
        if index is None:
            index = retained.selected_point.q
            if self._bias is not None:
                adjustment = self._bias.coefficients() - retained.coef()
                if np.any(adjustment):
                    delta = adjustment
            needs_recovery = changed_target or delta is not None
        rows = (
            prediction.retained_rows(sample.positions, self._sample_view.positions)
            if needs_recovery or data is not None or kind == "residual" else slice(None)
        )
        if needs_recovery or data is not None:
            matrix = None
            if data is not None:
                grouping = retained.sample._final_grouping
                assert grouping is not None
                prediction.check_fitted_groups(
                    data, labels,
                    (
                        (names, block.levels, block.codes)
                        for names, block in zip(
                            self.parts.fixed_effects, grouping.blocks, strict=True
                        )
                        if any(name in data for name in names)
                    ),
                )
                matrix = prediction.replayed_matrix(self.design, data)
            reads_slopes = matrix is not None or delta is not None
            beta = self.coef() if reads_slopes else None
            original = sample.data.design[rows] if reads_slopes else None
            if needs_recovery:
                def recover() -> RecoveredIndex:
                    assert index is not None
                    origin = (
                        original_log_index(index, sample.omega)
                        if changed_target else index
                    )
                    base = calibration_base(
                        sample, rows, origin, beta=beta, original=original, delta=delta,
                        working=working,
                    )
                    return calibrate_index(
                        sample, joint_groups(retained.sample), rows, base,
                        variance=self.estimator.variance,
                        controls=self.absorbed_options,
                        start="retained_index",
                        working=working,
                    )

                index = cache.get(recover)
            if matrix is not None:
                assert beta is not None
                assert original is not None
                index = prediction.counterfactual_index(
                    matrix, self.design.columns,
                    beta, original, sample.data.column_names, q=index, omega=omega,
                )
        if raw:
            series = prediction.raw_outcome_series(
                index, labels, counterfactual=data is not None,
            )
        elif kind == "residual":
            series = prediction.residual_series(
                index, sample.problem.response[rows], labels, omega,
            )
        else:
            series = prediction.fitted_series(
                index, labels, omega, counterfactual=data is not None,
            )
        recovered = cache.result
        if recovered is not None:
            series.attrs["calibration"] = asdict(recovered.audit)
        return series

    def _absorbed_count(self, record: object) -> str | None:
        """Fixed-effect log-OLS: the count of the absorbed effects of ``record``.

        ``"fixest"`` or ``"exact"`` (ruling 80), read from the convention the record
        applied, on a request whose factor or reference reads a parameter count
        (``AppliedConvention.reads_count``: HC1, ``N/(N-K*)``, the ``t``
        reference); ``None`` on a request that reads none, as the default
        ``"stata"`` robust request, where the count changes no number, on the other
        routes and for a record that applied no convention.  Neither ``fixest``'s
        nor ``pyfixest``'s ``etable`` shows the count.
        """
        applied = getattr(record, "applied", None)
        if self.organization != "linear" or applied is None or not applied.reads_count:
            return None
        return str(applied.convention.values.absorbed_count)

    def _count_fields(self, record: object) -> dict[str, object]:
        """Fixed-effect log-OLS: the counts of ``record`` in its covariance metadata.

        ``rank``: the exact rank of the design, the slopes and the indicators, where
        the request forms it (``absorbed_linear.rank_formed``), else ``None``;
        ``K``: the parameter count that the factor or the reference reads, ``K*`` of
        the convention's counts (HC1's ``K`` on a request without clusters), present
        only on a request that reads one.  Empty on the other routes and for a record
        that applied no convention.
        """
        applied = getattr(record, "applied", None)
        if self.organization != "linear" or applied is None:
            return {}
        method = record.request.method if isinstance(record, RetainedHC) else None
        counts = applied.counts
        exact = rank_formed(method, applied.convention)
        found: dict[str, object] = {"rank": int(counts.rank) if exact else None}
        if applied.reads_count:
            found["K"] = int(counts.k_factor)
        return found

    def _root_trace(self) -> dict[str, object]:
        """The selected-root record's trace fields; none on another route.

        The operation of the root stages and the organization requested at the fit
        stay apart; the initializer, its certification, the path and the work are
        read from the retained record, never re-formed.
        """
        if self.retained_result is None:
            return {}
        root = self.retained_result.envelope.root
        if root is None:
            return {}
        initializer = root.initializer
        return {
            "operation": root.operation,
            "initializer": initializer.kind,
            "initializer_variance": (
                None if initializer.variance is None else initializer.variance.tau
            ),
            "initializer_certified": initializer.certified,
            "initializer_converged": initializer.converged,
            "initializer_status": initializer.status,
            "initializer_gap": initializer.gap,
            "merit_metric": root.root_options.merit_metric,
            "merit_formed": root.merit is not None,
            "stages": root.stage_variances,
            "target_stage": root.target_stage,
            "continuation_used": root.continuation_used,
            "iterations": root.iterations,
            "evaluations": root.evaluations,
            "root_iterations": root.root_iterations,
            "root_evaluations": root.root_evaluations,
            "root_route": root.route,
        }

    def _covariance_record(
        self, record: RetainedInference | RetainedHC | SaturatedCovariance,
    ) -> Mapping[str, object]:
        """Record the active report while preserving its original convention."""
        attrs = {str(k): v for k, v in _vcov_attrs_from_retained(record).items()}
        attrs.update(self._count_fields(record))
        counted = self._absorbed_count(record)
        if counted is not None:
            attrs["absorbed_count"] = counted
        if self._gppml_covariance is not None:
            adjustment = self._reporting_adjustment(record)
            attrs["variance_covariance"] = (
                "estimated_shape" if adjustment is not None else "fixed_shape"
            )
            if adjustment is not None:
                attrs["diagnostics"] = adjustment.diagnostics
        return _frozen(attrs)

    def _build_provenance(self) -> Provenance:
        cov_label = naming.coverage(self.estimator, certification=self.certification)
        # Ordinary scalar provenance is not a request for the canonical certificate
        # or historical presentation graphs.  Rich access remains detached outward.
        compact = (
            RetainedAbsorbedEnvelope._certificate_data(self.retained_result.envelope)
            if type(self.retained_result) is RetainedAbsorbedResult
            else None
        )
        cert = (
            None
            if self.retained_result is None
            else self.retained_result.certificate
            if compact is None
            else compact
        )
        outcome = (
            self.unsolved_outcome
            if self.retained_result is None
            else self.retained_result.outcome
        )
        opts_dict: dict[str, object] = {
            "certification": self.certification,
            "sample_request": (None if outcome is None else asdict(outcome.request)),
            "solver_options": self.solver_options.to_dict(),
            "absorbed": self.organization,
            "absorbed_options": self.absorbed_options.to_dict(),
            "max_dense_bytes": self.max_dense_bytes,
        }
        if self._bias is not None:
            opts_dict["bias_correction"] = self._bias.to_dict()
        if self.organization == "iols":
            configured = self._iols_options or IolsOptions(iols_backend="numpy")
            opts_dict["iols_options"] = {**configured.to_dict(), "iols_backend": "numpy"}
        if self._sample_analysis is not None:  # R61, R68: what ran before the solve
            opts_dict["sample_analysis"] = self._sample_analysis
        if self.operation is not None and self.root_options is not None:
            opts_dict["operation"] = self.operation
            opts_dict["root_options"] = self.root_options.to_dict()
        cov_dict: Mapping[str, object] | None = None
        record = self._reported_inference()
        if self.success and record is not None:
            cov_dict = self._covariance_record(record)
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
                "dropped_singleton": self._sample_view.dropped_singleton,
                "dropped_separated": self._sample_view.dropped_separated,
                "dropped_collinear": self._sample_view.dropped_collinear,
            }
        )
        formula_rec = _frozen(
            {
                "terms": tuple((term, tuple(cols)) for term, cols in self.design.terms),
                "variables": tuple(self.design.variables),
                "formulaic": self.design.formulaic_version,
                "names": self._sample_view.column_names,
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
        history = (
            RetainedAbsorbedEnvelope._history_data(self.retained_result.envelope)
            if type(self.retained_result) is RetainedAbsorbedResult
            else None
        )
        root_trace = self._root_trace()
        trace_rec = None
        if self.retained_result is not None:
            if history is None:
                exposed = self.retained_result.history
                message = exposed.message
                reason = exposed.reason
                attempts = len(exposed.attempts)
                iterations = sum(step.iterations for step in exposed.attempts)
            else:
                message, reason = history.message, history.reason
                attempts = len(history.attempts)
                iterations = sum(
                    step.iteration.iterations for step in history.attempts
                    if step.iteration is not None
                )
            trace_rec = _frozen({
                "organization": self.organization,
                "n_attempts": attempts,
                "reason": reason,
                "iterations": iterations,
                **root_trace,
            })
        solver = (
            "linear absorbed least squares"
            if self.organization == "linear"
            else f"newton ({self.organization})"
        )
        if self.organization == "iols":
            solver = "IOLS (absorbed fixed effects)"
            if self.retained_result is not None:
                work = self.retained_result.history.work
                assert isinstance(work, RetainedIolsWork)
                trace_rec = _frozen({
                    "organization": self.organization,
                    "reason": self.retained_result.history.reason,
                    **asdict(work),
                })
        if self.operation is not None:
            route = None if trace_rec is None else trace_rec.get("root_route")
            executed = f"; {route}" if route else ""
            solver = (
                f"root newton ({self.operation}; requested organization "
                f"{self.organization!r}{executed})"
            )
        convergence = (
            self.retained_result.convergence
            if self.certification == "convergence" and self.retained_result is not None
            else None
        )
        evidence = None
        if convergence is not None:
            check = convergence.check
            evidence = _frozen({
                **asdict(check),
                "accepted": check.accepted,
                "message": check.message,
                "work": tuple(asdict(step) for step in convergence.work),
                **({"inference_failure": convergence.inference_error} if convergence.inference_error else {}),
                **({"unusable_coefficients": convergence.unusable_coefficients} if convergence.unusable_coefficients else {}),
            })
        if self._linear_check is not None:
            evidence = _frozen({
                **asdict(self._linear_check), "accepted": self._linear_check.accepted,
                "message": self._linear_check.message,
                **({"unusable_coefficients": self._unusable_linear} if self._unusable_linear else {}),
            })
        return Provenance(
            convergence=evidence,
            versions=versions(),
            implementation=IMPLEMENTATION,
            solver=solver,
            carried_files=carried_files(None),
            options=_frozen(opts_dict),
            trace=trace_rec,
            linear=None,
            status=self.status,
            # Fixed-effect log-OLS by absorption holds no certificate (ruling 52):
            # its level is the envelope's, its degeneracy that of its covariance.
            level=(
                cert.level
                if cert is not None
                else None
                if self.retained_result is None or self.certification == "convergence"
                else self.retained_result.level
            ),
            certified=self.certified,
            degenerate=(
                bool(np.any(self._standard_errors(record) == 0))
                if record is not None and self._reporting_adjustment(record) is not None
                else
                (
                    bool(cert.degenerate)
                    if cert is not None
                    else bool(
                        self.success
                        and record is not None
                        and np.any(record.standard_errors == 0)
                    )
                )
                if self._inference_override is None
                else bool(np.any(self._inference_override.standard_errors == 0))
            ),
            coverage=_frozen({"label": cov_label.label, "basis": cov_label.basis}),
            estimator=_frozen(self.estimator.to_dict()),
            sample=sample_rec,
            formula=formula_rec,
            covariance=cov_dict,
            references=citations.references(self.estimator),
            requested_start=req_start,
            existence=None if self._existence is None else _frozen(self._existence),
            failure=None
            if self.success
            else _frozen(
                {
                    "status": self.status,
                    "message": None if self.retained_result is None else message,
                }
            ),
        )
