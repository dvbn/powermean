"""Accepted-point checks and requested-bread influence for absorbed IOLS."""

from typing import NamedTuple

import numpy as np

from powermean.fe.absorb_numeric import prepare_weights
from powermean.fe.certificate_basis import _produced_retained_action, certificate_basis
from powermean.fe.reductions import immutable_array
from powermean.inference.absorbed_linear import exact_coordinates
from powermean.inference.bread import checked_factor_rows, checked_within_rows
from powermean.inference.convention import _scale_ordinary_estimate, robust_factor
from powermean.inference.provider import direct_standard_errors
from powermean.inference.vcov import ordinary_hc_covariance
from powermean.interface.sample import _EXISTENCE_BASIS
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_geometry import moment
from powermean.solve.absorbed_certificate_point import FreshRows, InnerControls
from powermean.solve.convergence import EquationCheck
from powermean.solve.iols.absorbed_projection import EffectSpace, ModelSpace
from powermean.solve.joint_absorbed_step import solve as grouped_action
from powermean.solve.joint_newton_check import _observed_action
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.newton_check import index_check
from powermean.solve.reported import saturated
from powermean.solve.support import analyze_sample_support
from powermean.solve.support_problem import SupportProblem
from powermean.solve.support_witness import dual_witness
from powermean.solve.warm_joint_native import NativeProjection


class SlopeInference(NamedTuple):
    """Ordinary slope inference on the reported coefficient scale."""

    covariance: FloatArray | None
    standard_errors: FloatArray
    covariance_error: str | None = None
    note: str | None = None


class IndexCorrectionError(ArithmeticError):
    """The finite point failed the original-index correction test."""


class EndpointRows(NamedTuple):
    """Performed check and optional influence in the active solver coordinates."""

    check: EquationCheck
    influence: FloatArray | None
    saturated: bool = False


def confirm_overlap(sample, family, space, point, controls, *, _reuse_rectifier_design=False):
    """Use the fitted score as an overlap witness, then the existing LP if needed."""
    weight = space.effects.weight
    problem = SupportProblem(
        sample.problem.response,
        space.x,
        tuple(sample.active_names),
        sample.grouping,
        sample.positions,
        weight,
        sample.problem.offset,
        family,
        sample.omega,
    )
    # Project out the small finite-iteration component of the raw score.
    residual = point.rows.score - space.lift(space.project(point.rows.score))
    witness = dual_witness(
        problem,
        -weight * residual,
        np.empty(0, dtype=np.intp),
        tolerance=controls.lp.tolerance,
        threshold=controls.lp.threshold,
    )
    if not witness.passed:
        reuse = {"_reuse_rectifier_design": True} if _reuse_rectifier_design else {}
        report = analyze_sample_support(problem, controls, **reuse)
        if report.status != "complete" or report.separated.size:
            raise ArithmeticError(
                f"finite support unconfirmed on retained rows: {report.status}; "
                f"separated input positions {report.positions.tolist()}"
            )


def _indicator_rank(sample, space, basis):
    """Use an existing exact rank, or compute indicator coordinates on these rows."""
    if basis is not None:
        return basis.n_kept
    effects = space.effects
    if effects.indicator_rank is not None:
        return effects.indicator_rank
    offered = vars(sample).get(_EXISTENCE_BASIS)
    if (
        isinstance(offered, tuple)
        and len(offered) == 2
        and _produced_retained_action(offered[0], sample, basis_only=True) is not None
    ):
        return offered[0].n_kept
    n = len(effects.weight)
    return exact_coordinates(effects.groups, np.arange(n, dtype=np.intp), n).rank


def inference_saturated(sample, space, basis=None):
    """Test the identified dimension against the statistical count on retained rows."""
    effects = space.effects
    n = len(effects.weight)
    if not space.k or n > space.k + effects.bounds[-1]:
        return False
    # Identified rank is at most the number of physical rows. One extra replica
    # rules out saturation. The first FE block already holds the raw group totals;
    # their sum is exact for admitted integer frequencies (at most 2**53).
    if (
        sample.data.weights is not None
        and sample.data.weights.frequency
        and int(effects.mass[0].sum()) > n
    ):
        return False
    return saturated(n, space.k + _indicator_rank(sample, space, basis))


def _zero_curvature_action(sample, x, basis, rows, score, inner, tol, influence):
    """Offer the original nonnegative action with its undivided row score."""
    try:
        prepared = prepare_weights(basis.grouping, rows.curvature)
        offer = grouped_action(
            NativeProjection(basis.grouping, sample.active_names),
            x,
            basis,
            prepared,
            rows.b,
            tolerance=inner.tolerance,
            max_sweeps=inner.max_sweeps,
            acceleration=inner.acceleration,
            score=score,
        )
        if offer.step is None:
            return None, None, offer.reason
        projection = offer.projection
        if x.shape[1] and (projection is None or offer.gram is None):
            # At an exact zero score the grouped action can return before rank
            # qualification of the slopes on the positive-curvature rows.
            return None, None, "no observed slope rank qualification"
        multiplicity = rows.weights if rows.frequency else np.ones(rows.b.shape)
        check = index_check(offer.step.change, multiplicity, tol)
        if not influence or not check.passed:
            return check, None, ""
        assert projection is not None
        found = checked_within_rows(
            x, prepared, projection.residual, rows.b, inner, gram=offer.gram
        )
        if found is None:
            return None, None, "observed grouped influence check declined"
        return check, found, ""
    except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError) as error:
        return None, None, str(error)


def endpoint_rows(sample, fit_space, point, bread, tol, *, basis=None):
    """One unapplied observed-index Newton action. Share its metric with inference."""
    x, effects = fit_space.x, fit_space.effects
    weight = effects.weight
    observed, fisher, score = (
        point.rows.observed_curvature,
        point.rows.fisher_curvature,
        point.rows.score,
    )
    frequency = (
        sample.data.weights is not None and sample.data.weights.kind == "frequency"
    )

    def metric(curvature):
        if np.all(curvature == 1):
            return fit_space
        weighted_effects = EffectSpace(
            effects.groups, weight * curvature,
            allow_fast=effects.allow_fast, factor_fe=effects.factor_fe,
            cell_graph=effects.cell_graph, fallbacks=effects.fallbacks,
            native_projection=effects.native_projection,
        )
        if effects.component_factors_requested:
            weighted_effects.admit_component_factors()
        return ModelSpace(x, weighted_effects, normalized=(fit_space.design, fit_space.sd))

    same = bread == "observed" or np.array_equal(observed, fisher)
    need_influence = bread is not None and bool(fit_space.k)
    observed_space = factor = influence = None
    saturated = False
    if np.all(observed > 0):
        observed_space = metric(observed)
        check = index_check(
            observed_space.lift(
                observed_space.project(score / observed, role="newton check")
            ),
            weight if frequency else np.ones_like(weight),
            tol,
        )
    else:
        if basis is None:
            basis = certificate_basis(sample.grouping)
        rows = FreshRows(weight * score, weight * observed, weight, frequency)
        original = moment(x, rows.b, basis)
        saturated = need_influence and inference_saturated(sample, fit_space, basis)
        need_influence = need_influence and not saturated
        options = AbsorbedOptions(absorbed="index")
        inner = InnerControls(
            options.absorb_tol_final,
            options.absorb_max_sweeps,
            options.absorb_acceleration,
            None,
        )
        check = None
        if np.all(observed >= 0):
            check, influence, reason = _zero_curvature_action(
                sample, x, basis, rows, original, inner, tol, same and need_influence
            )
        else:
            reason = "signed observed curvature"
        if check is None:
            effects.fallbacks.append(f"observed endpoint uses checked factor: {reason}")
            _, check, factor = _observed_action(
                x, basis, rows, original, tol, layout=None, steps=[], reused_score=True
            )
    if not check.passed:
        raise IndexCorrectionError(
            f"original-index Newton correction failed: {check.residual:g}"
        )
    if not need_influence:
        return EndpointRows(check, None, saturated)
    if observed_space is not None and inference_saturated(sample, fit_space, basis):
        return EndpointRows(check, None, True)
    if influence is None:
        if same and factor is not None:
            influence, _ = checked_factor_rows(
                x,
                basis,
                rows.b,
                rows.curvature,
                factor.matrix,
                bread=bread,
                inner=inner,
                _shared=(factor.scale, factor.record, factor.factor),
            )
        else:
            if not same:
                observed_space = None
            final = observed_space if same else metric(fisher)
            curvature = observed if same else fisher
            influence = final.slope_map.T * (score / curvature)[:, None]
            influence /= final.sd
    return EndpointRows(check, influence)


def endpoint(sample, fit_space, point, bread, tol):
    """Retain the private comparison entry's ordinary robust covariance."""
    result = endpoint_rows(sample, fit_space, point, bread, tol)
    influence = result.influence
    covariance = None if influence is None else slope_covariance(sample, influence)
    return covariance, result.check.residual


def slope_covariance(sample, influence):
    """Contract original-row influence under the frozen Stata robust convention."""
    if not influence.shape[1]:
        return None
    weights = sample.data.weights
    frequencies = weights.values if weights is not None and weights.frequency else None
    order = sample.order_scale
    primitive = ordinary_hc_covariance(influence, frequencies=frequencies, order=order)
    count = weights.effective_n if weights is not None else len(influence)
    scaled = _scale_ordinary_estimate(primitive, robust_factor(count), count, "robust")
    errors = immutable_array(direct_standard_errors(scaled, order))
    try:
        reported = (
            order.covariance(scaled.covariance)
            if scaled.exact is None
            else scaled.exact.reported(order)
        )
    except FloatingPointError as exc:
        return SlopeInference(None, errors, covariance_error=str(exc))
    return SlopeInference(immutable_array(reported), errors)
