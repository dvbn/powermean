"""Private same-sample G-PPML covariance for the reviewed regular joint domain.

Application requires common-zero held variance moments, an identified interior
shape, and centered score packets on the requested independent units. In power
G-PPML the regular calculation uses an inference-scale smooth approximation
for the pilot derivative through the float casts. A privately qualified support
margin can give an exact zero derivative through the cast codes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from powermean.data.sample_fe_state import same_bits, same_blocks
from powermean.fe.absorb_numeric import prepare_weights
from powermean.fe.certificate_basis import CertificateBasis
from powermean.fe.profile_arithmetic import _cached_rows
from powermean.fe.reductions import group_sum, immutable_array
from powermean.inference.ssc import direct_errors
from powermean.inference.vcov import _result as covariance_estimate
from powermean.model.rows import evaluate_rows
from powermean.model.variance import NB2Variance, PowerVariance
from powermean.solve.gppml_variance import MomentFit, NB2MomentFit
from powermean.solve.joint_absorbed_step import solve as grouped_joint_solve
from powermean.solve.joint_coordinates import CoordinateMap
from powermean.solve.newton_check import checked_action, dense_action
from powermean.solve.warm_joint_native import NativeProjection

if TYPE_CHECKING:
    from powermean.data.sample_fe_state import FESample
    from powermean.model.order_scale import OrderScale
    from powermean.model.variance import FloatArray
    from powermean.solve.absorbed_certificate import CandidateAudit
    from powermean.solve.absorbed_certificate_point import AdmittedPoint
    from powermean.solve.absorbed_scale_records import CovarianceRecord
    from powermean.solve.absorbed_scale_request import CovarianceRequest
    from powermean.solve.gppml_variance import PowerMomentFit
    from powermean.solve.joint_absorbed_step import JointWork
    from powermean.solve.m1_options import AbsorbedOptions
    from powermean.systems.profiled import Absorbed, ProfiledProblem


@dataclass(frozen=True, eq=False)
class GPPMLCovarianceUnavailable:
    """A private scope or numerical limitation, separate from mean-fit admission."""

    reason: str
    pilot_actions: int = 0
    pilot_work: JointWork | None = None
    pilot_reused_projection: bool = False
    seconds: float | None = None


@dataclass(frozen=True, eq=False)
class GPPMLCovariance:
    """The separately computed covariance, on the public coefficient scale."""

    covariance: FloatArray
    standard_errors: FloatArray
    shape_loading: FloatArray
    moment_loading: FloatArray
    fitting_weight: FloatArray
    pilot_count: int
    pilot_actions: int
    pilot_work: JointWork | None
    pilot_reused_projection: bool
    diagnostics: tuple[str, ...]
    seconds: float


@dataclass(eq=False)
class JointGPPMLCovarianceRequest:
    """One private opt-in to the regular joint calculation.

    The caller supplies the statistical qualifications above. An orthogonal
    call uses its ordinary covariance and omits this request entirely.
    """

    power_separated_codes: bool = False
    result: GPPMLCovariance | GPPMLCovarianceUnavailable | None = field(
        default=None, init=False
    )


@dataclass(frozen=True, eq=False)
class JointVariancePilot:
    """Borrowed pilot endpoint and the two contracted variance row quantities."""

    sample: FESample
    basis: CertificateBasis | None
    problem: ProfiledProblem
    index: FloatArray
    count: int
    weight: FloatArray
    moment_loading: FloatArray
    direct: FloatArray
    index_derivative: FloatArray | None
    controls: AbsorbedOptions
    projection: Absorbed | None
    seconds: float


def _smooth_power_derivative(fit: PowerMomentFit, outcome: FloatArray) -> FloatArray:
    """Differentiate the unrounded, floored variance error in pilot log units."""
    h, power = fit.coefficients
    derivative = outcome - fit.mean
    derivative *= -2.0
    derivative *= fit.mean
    if power == 0.0:
        return derivative

    log_mean = np.log(fit.mean)
    if np.any(log_mean == fit.log_floor):
        raise ValueError("the smooth pilot derivative is undefined at the floor")
    above_floor = log_mean > fit.log_floor
    np.multiply(log_mean, power, out=log_mean, where=above_floor)
    np.exp(log_mean, out=log_mean, where=above_floor)
    np.multiply(log_mean, h * power, out=log_mean, where=above_floor)
    np.subtract(derivative, log_mean, out=derivative, where=above_floor)
    return derivative


def joint_variance_pilot(
    fit: MomentFit,
    request: JointGPPMLCovarianceRequest,
    *,
    sample: FESample,
    basis: CertificateBasis | None,
    problem: ProfiledProblem,
    index: FloatArray,
    controls: AbsorbedOptions,
    projection: Absorbed | None,
) -> JointVariancePilot:
    """Contract the accepted moments before their instrument matrix is released."""
    started = perf_counter()
    h, shape = fit.coefficients
    if h <= 0.0:
        raise ValueError("the interior variance calculation requires positive scale")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        if isinstance(fit, NB2MomentFit):
            if shape <= 0.0:
                raise ValueError(
                    "regular interior NB2 covariance requires positive shape"
                )
            # The optimizer fits j, not kappa; use its exact accepted j.
            extraction = np.array([-shape / h, 1.0]) / h
            derivative = -fit.design
            error = fit.squared_residual - fit.basis @ fit.coefficients
        else:
            if request.power_separated_codes and not fit.stata_float:
                raise ValueError("separated power codes require the cast variance fit")
            extraction = np.array([0.0, 1.0])
            powered = np.exp(shape * fit.log_mean)
            derivative = (
                -np.column_stack(
                    (
                        fit.weighted.T @ powered,
                        fit.weighted.T @ (h * fit.log_mean * powered),
                    )
                )
                / fit.count
            )
            del powered
            error = fit.error

        action = derivative.T @ fit.weight
        # Solve in the two fitted coordinates using the actual last W, and
        # keep both columns so that estimating scale affects the shape loading.
        loading = dense_action((action @ derivative).T, extraction) @ action
        row_loading = (fit.instruments @ loading) / fit.count
        direct = -row_loading * error
        index_derivative = None
        if isinstance(fit, NB2MomentFit):
            means = fit.basis[:, 0]
            derivative_at_mean = -2.0 * (problem.z - means) - h - 2.0 * shape * means
            index_derivative = row_loading * derivative_at_mean * means
        elif not request.power_separated_codes:
            # Only the derivative through the pilot is smoothed. The held
            # moment levels, h/power Jacobian and fitting weight use the casts.
            index_derivative = _smooth_power_derivative(fit, problem.z)
            index_derivative *= row_loading
    return JointVariancePilot(
        sample,
        basis,
        problem,
        index,
        fit.count,
        fit.weight,
        loading,
        direct,
        index_derivative,
        controls,
        projection,
        perf_counter() - started,
    )


def _index_moment(
    design: FloatArray, basis: CertificateBasis, values: FloatArray
) -> FloatArray:
    """Scatter a single index direction without making an n-by-slopes temporary."""
    slopes = design.shape[1]
    found = np.empty(slopes + basis.n_kept)
    found[:slopes] = design.T @ values
    for block, positions in zip(basis.grouping.blocks, basis.positions, strict=True):
        kept = positions >= 0
        sums = group_sum(values, block.codes, block.n_levels)
        found[slopes + positions[kept]] = sums[kept]
    return found


def _pilot_shape_rows(
    pilot: JointVariancePilot,
    native: NativeProjection | None,
) -> tuple[FloatArray, int, JointWork | None, bool] | GPPMLCovarianceUnavailable:
    """Apply the exact pilot adjoint with the existing grouped normal solver."""
    if pilot.index_derivative is None or not np.any(pilot.index_derivative):
        return pilot.direct, 0, None, False
    basis, problem = pilot.basis, pilot.problem
    if basis is None or basis.grouping is not pilot.sample.grouping:
        raise ValueError("the pilot has no compatible prepared incidence basis")
    design = problem.design
    rhs = _index_moment(design, basis, pilot.index_derivative)
    if not np.any(rhs):
        return pilot.direct, 0, None, False

    prepared = getattr(problem, "_initial", None)
    rows = (
        evaluate_rows(problem.z, pilot.index, variance=problem.variance)
        if prepared is None
        else _cached_rows(prepared, pilot.index)
    )
    # Both stages of this adapter use unweighted FE rows.
    curvature = rows.observed_curvature
    if (curvature < 0).any():
        raise ValueError("the observed pilot metric is outside the grouped action")
    if (
        native is None
        or native.grouping is not basis.grouping
        or native.columns != problem.columns
    ):
        native = NativeProjection(basis.grouping, problem.columns)
    projection = pilot.projection
    if projection is not None and (
        projection.matrix is None
        or projection.failure
        or not projection.result.converged
        or projection.result.state.grouping is not problem.grouping
        or projection.result.state.columns != problem.columns
        or not same_bits(projection.weights, curvature)
        or (
            problem.grouping is not basis.grouping
            and not same_blocks(problem.grouping, basis.grouping)
        )
    ):
        projection = None
    controls = pilot.controls
    # H = X_full' diag(curvature) X_full is the actual symmetric negative
    # score derivative here. The grouped forward action solves H' y = B'lambda.
    offer = grouped_joint_solve(
        native,
        design,
        basis,
        prepare_weights(basis.grouping, curvature),
        pilot.index_derivative,
        tolerance=controls.absorb_tol_final,
        max_sweeps=controls.absorb_max_sweeps,
        acceleration=controls.absorb_acceleration,
        coordinate_map=CoordinateMap(basis),
        projection=None if projection is None else projection.result,
        gram=None if projection is None else projection.matrix,
        score=rhs,
    )
    if offer.step is None:
        return GPPMLCovarianceUnavailable(
            f"the grouped pilot adjoint declined: {offer.reason}",
            pilot_actions=1,
            pilot_work=offer.work,
            pilot_reused_projection=projection is not None,
        )
    index = offer.step.change
    try:
        checked_action(
            rhs,
            offer.step.solved,
            lambda _: _index_moment(design, basis, curvature * index),
        )
    except ArithmeticError as error:
        return GPPMLCovarianceUnavailable(
            str(error),
            pilot_actions=1,
            pilot_work=offer.work,
            pilot_reused_projection=projection is not None,
        )
    # H da = p for the positive pilot score and its negative derivative H.
    # The GMM effect is -lambda B da. Its row average is already in the RHS.
    return pilot.direct - rows.score * index, 1, offer.work, projection is not None


def _observed_final(
    audit: CandidateAudit,
) -> tuple[AdmittedPoint, CovarianceRequest, FloatArray, OrderScale, CovarianceRecord]:
    """Borrow the raw observed slope rows and their original covariance convention."""
    convergence, certificate = audit.convergence, audit.certificate
    if convergence is not None and convergence.inference is not None:
        inference = convergence.inference
        point, request = inference.point, inference.request
        observed = inference.influence
        order, covariance = inference.order, inference.covariance
    elif certificate is not None and certificate._scale is not None:
        scale = certificate._scale
        point, request, observed = (
            certificate.point,
            scale.input.request,
            scale.evidence.influence,
        )
        order, covariance = scale.input.order, scale.evidence.covariance
    else:
        raise ValueError("the final point supplies no raw observed slope influence")
    if (
        observed is None
        or request.bread != "observed"
        or request.kind != "cluster"
        or request.uses_multiway
        or request.adjustment == "wz"
        or covariance.count != point.sample.count
    ):
        raise ValueError("the covariance request has no compatible raw observed view")
    return point, request, observed, order, covariance


def joint_gppml_covariance(
    pilot: JointVariancePilot, audit: CandidateAudit
) -> GPPMLCovariance | GPPMLCovarianceUnavailable:
    """Use the actual issued observed rows before retained inference discards them."""
    started = perf_counter()
    point, request, observed, order, covariance = _observed_final(audit)
    if point.sample.omega != pilot.sample.omega or (
        point.sample is not pilot.sample
        and not np.array_equal(point.sample.positions, pilot.sample.positions)
    ):
        raise ValueError("the joint stage rows are not in the same admitted order")
    if point.sample.data.weights is not None or pilot.sample.data.weights is not None:
        raise ValueError("the joint covariance adapter requires unweighted rows")

    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        variance = point.variance
        if isinstance(variance, NB2Variance) and variance.kappa > 0.0:
            # d score / d kappa = score * [-m/(1+kappa*m)], formed in log units.
            multiplier = -np.exp(-np.logaddexp(-point.q, np.log(variance.kappa)))
        elif isinstance(variance, PowerVariance):
            multiplier = -point.q
        else:
            raise ValueError("this variance face has no regular interior adjustment")
        loading = observed.T @ multiplier
        actions = 0
        work = None
        reused_projection = False
        if np.any(loading):
            convergence = audit.convergence
            native = None if convergence is None else convergence._native
            action = _pilot_shape_rows(pilot, native)
            if isinstance(action, GPPMLCovarianceUnavailable):
                return replace(action, seconds=pilot.seconds + perf_counter() - started)
            shape, actions, work, reused_projection = action
            _, codes = request.clusters[0]
            count = int(codes.max()) + 1
            total = group_sum(observed, codes, count).copy()
            shape = group_sum(shape, codes, count)
            for slope, slope_loading in enumerate(loading):
                total[:, slope] += slope_loading * shape
            estimate = covariance_estimate(
                covariance.factor * (total.T @ total),
                method="G-PPML",
                nobs=covariance.count,
                df_resid=None,
                correction="estimated_shape",
                factor=covariance.factor,
            )
            theta_covariance, diagnostics = estimate.covariance, estimate.diagnostics
        else:
            theta_covariance = covariance.covariance
            diagnostics = covariance.estimate.diagnostics
    reported = order.covariance(theta_covariance)
    errors = direct_errors(theta_covariance, order)
    return GPPMLCovariance(
        reported,
        errors,
        order.coefficients(loading),
        immutable_array(pilot.moment_loading),
        immutable_array(pilot.weight),
        pilot.count,
        actions,
        work,
        reused_projection,
        diagnostics,
        pilot.seconds + perf_counter() - started,
    )
