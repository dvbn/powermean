"""Original row terms on a represented ordinary convex power-mean point."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

from powermean.data.retained import OrderSample
from powermean.model.log_affine import AffinePoint, fitted_means, original_residual
from powermean.model.log_exact import ExactLogOrigin, exact_log_origin
from powermean.model.log_partial import (
    ExactLogProjection,
    LogRowBasis,
    exact_log_projection,
    log_row_basis,
)
from powermean.model.rows import RowEvaluation, original_log_rows
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance, _finite_result
from powermean.systems.joint import JointEvaluation, JointReplay, JointSystem

Coordinates = tuple[Fraction, ...]


@dataclass(frozen=True)
class RepresentedPoint:
    """The solver coordinates and an optional proof of an exact response fit."""

    exact: Coordinates
    origin: ExactLogOrigin | None = None
    projection: ExactLogProjection | None = None
    basis: LogRowBasis | None = None

    def rounded(self) -> FloatArray:
        try:
            return np.asarray(self.exact, dtype=np.float64)
        except OverflowError as error:
            raise FloatingPointError("represented coefficients are not finite") from error

    def reported(self, sample: OrderSample) -> AffinePoint:
        """Apply the column scale and mean order before rounding."""
        order = Fraction(sample.omega)
        return AffinePoint.of(tuple(
            value / (order * Fraction(scale))
            for value, scale in zip(self.exact, sample.design.scale, strict=True)
        ))

    @property
    def reporting_radius(self) -> Coordinates:
        if self.origin is not None:
            return self.origin.radius
        return () if self.projection is None else self.projection.radius


@dataclass(frozen=True, eq=False)
class OriginalRows:
    sample: OrderSample
    outcome: FloatArray
    design: FloatArray
    scaled_design: FloatArray
    offset: FloatArray
    exposure: FloatArray | None
    log_outcome: FloatArray
    variance: PowerVariance | NB2Variance

    @classmethod
    def from_sample(cls, sample: OrderSample, system: JointSystem) -> OriginalRows | None:
        """Retain positive active outcomes in the same scaled design coordinates."""
        variance = system.variance
        if sample.omega == 0.0 or (
            isinstance(variance, PowerVariance) and not 1 <= variance.tau <= 2
        ):
            return None
        active = system.units.identifiers
        full = not system.units.inactive.size
        data = sample.data
        y = data.y if full else data.y[active]
        if np.any(y <= 0.) or np.any(system.active_z <= 0.):
            return None
        design = data.design if full else data.design[active]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            reconstructed = system.active_design * sample.design.scale
            log_y = sample.omega * np.log(y)
        if not np.array_equal(reconstructed, design) or not np.isfinite(log_y).all():
            return None
        if data.exposure is None:
            offset = data.offset if full else data.offset[active]
            exposure = None
        else:
            offset = np.zeros_like(y)
            exposure = data.exposure if full else data.exposure[active]
        return cls(sample, y, design, system.active_design, offset, exposure, log_y, variance)

    def proved_point(self) -> RepresentedPoint | None:
        """Interpolate the exact log response only after proving the full identity."""
        origin = exact_log_origin(self.design, self.outcome, self.offset, exposure=self.exposure)
        if origin is None:
            return None
        order = Fraction(self.sample.omega)
        values = tuple(
            beta * order * Fraction(scale)
            for beta, scale in zip(origin.reported, self.sample.design.scale, strict=True)
        )
        return RepresentedPoint(values, origin)

    def proved_basis(self) -> LogRowBasis | None:
        # The active design is an exact power-of-two scaling of the stored
        # rows. Prove the same support in the smaller coordinates, then lift.
        basis = log_row_basis(self.scaled_design)
        if basis is None:
            return None
        inverse = tuple(tuple(value / Fraction(scale) for value in row)
                        for row, scale in zip(basis.inverse, self.sample.design.scale, strict=True))
        return replace(basis, inverse=inverse)

    def proved_projection(self, basis: LogRowBasis) -> ExactLogProjection | None:
        return exact_log_projection(
            basis, self.design, self.outcome, self.offset, exposure=self.exposure,
        )

    def projected(self, point: RepresentedPoint, proof: ExactLogProjection) -> RepresentedPoint:
        """Apply the proved rows' coordinate constraints in the original design."""
        order = Fraction(self.sample.omega)
        scale = tuple(order * Fraction(d) for d in self.sample.design.scale)
        reported = tuple(b / d for b, d in zip(point.exact, scale, strict=True))
        projected = proof.project(reported)
        exact = tuple(b * d for b, d in zip(projected, scale, strict=True))
        return RepresentedPoint(exact, projection=proof, basis=point.basis)

    def terms(self, point: RepresentedPoint) -> tuple[RowEvaluation, FloatArray]:
        if point.origin is not None:
            zero = np.zeros_like(self.log_outcome)
            return original_log_rows(self.log_outcome, self.log_outcome, zero, self.variance), zero
        kept = (
            slice(None) if point.projection is None
            else ~np.frombuffer(point.projection.rows, dtype=bool)
        )
        difference = _log_gap(
            self.outcome[kept], self.design[kept], self.offset[kept],
            None if self.exposure is None else self.exposure[kept],
            self.sample.omega, point.reported(self.sample),
        )
        if point.projection is not None:
            whole = np.zeros_like(self.log_outcome)
            whole[kept] = difference
            difference = whole
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            index = _finite_result(self.log_outcome - difference, "transformed index")
        return original_log_rows(self.log_outcome, index, difference, self.variance), difference

    def bound_system(
        self, system: JointSystem, point: RepresentedPoint, rows: RowEvaluation, gap: FloatArray,
    ) -> JointSystem:
        """Bind the row arithmetic and check scores in each resolution-limited component."""
        gamma = point.rounded()
        local_score = 0.
        if point.basis is not None:
            labels = point.basis.membership
            unit = np.finfo(float).eps * (2 * gamma.size + 4)
            resolution = unit * (
                1. + np.sum(np.abs(gamma)) + np.abs(self.log_outcome) + np.abs(system.active_offset)
            )
            for label in set(point.basis.components):
                group = labels == label
                if np.any(np.abs(gap[group]) > resolution[group]):
                    continue
                score = rows.score[group]
                nonzero = score != 0.
                if not nonzero.any():
                    continue
                design, weights = system.active_design[group], system.active_weights[group]
                # Within this proved independent block, a nearly vanishing
                # global moment can still hide an unbalanced local score.
                value, exponent = np.frexp(score)
                weight, weight_exponent = np.frexp(weights)
                exponent = exponent + weight_exponent
                exponent[~nonzero] = np.min(exponent[nonzero])
                with np.errstate(under="ignore"):
                    signed = np.ldexp(value * weight, exponent - np.max(exponent))
                total = np.abs(design).T @ np.abs(signed)
                valid = total > 0.
                if valid.any():
                    ratio = np.abs(design[:, valid].T @ signed) / total[valid]
                    local_score = max(local_score, float(np.max(ratio)))
        return system.at_point(gamma, rows, component_score=local_score)


def _log_gap(
    y: FloatArray, design: FloatArray, offset: FloatArray, exposure: FloatArray | None,
    omega: float, point: AffinePoint,
) -> FloatArray:
    gap = original_residual(y, offset, design, point=point, exposure=exposure)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return _finite_result(omega * gap, "original log difference")


def _response_difference(z: FloatArray, log_z: FloatArray, gap: FloatArray) -> FloatArray:
    """Form z - m from the log ratio, including when exponentiating m overflows."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        residual = -z * np.expm1(-gap)
        indirect = (gap != 0.0) & ((z < np.finfo(float).tiny) | ~np.isfinite(residual))
        d = gap[indirect]
        log_magnitude = np.log(-np.expm1(-np.abs(d))) + np.maximum(-d, 0.0)
        residual[indirect] = np.copysign(np.exp(log_z[indirect] + log_magnitude), d)
    return _finite_result(residual, "response residual")


def response_residuals(
    sample: OrderSample, evaluation: JointEvaluation | JointReplay, point: RepresentedPoint,
    variance: PowerVariance | NB2Variance,
) -> FloatArray:
    """Evaluate response residuals in their sample positions without variance weights."""
    units = evaluation.units
    active, inactive = units.identifiers, units.inactive
    poisson = PowerVariance(1.0)
    unweighted = variance == poisson or variance == NB2Variance(0.0)
    if unweighted and not inactive.size:
        return evaluation.residual
    data, omega = sample.data, sample.omega
    residual = np.empty_like(data.y)
    if unweighted or point.origin is not None:
        residual[active] = evaluation.residual if unweighted else 0.
        pending = inactive
    elif point.projection is not None:
        exact = np.frombuffer(point.projection.rows, dtype=bool)
        residual[active[exact]] = 0.
        pending = np.concatenate((active[~exact], inactive))
    else:
        pending = np.arange(units.nobs)
    positive = data.y[pending] > 0.
    selected = pending[positive]
    affine = point.reported(sample)
    if selected.size:
        y = data.y[selected]
        exposure = None if data.exposure is None else data.exposure[selected]
        offset = data.offset[selected] if exposure is None else np.zeros_like(y)
        gap = _log_gap(y, data.design[selected], offset, exposure, omega, affine)
        residual[selected] = _response_difference(
            sample.problem.response[selected], omega*np.log(y), gap,
        )
    zero = pending[~positive]
    if zero.size:
        powered = AffinePoint.of(tuple(Fraction(omega) * beta for beta in affine.exact))
        residual[zero] = -fitted_means(data.design[zero], omega * data.offset[zero], point=powered)
    return residual


def represented_system(
    system: JointSystem, sample: OrderSample, point: RepresentedPoint | None,
) -> JointSystem:
    """Replay the original row evaluation for the accepted point of a fit."""
    if point is None:
        return system
    source = OriginalRows.from_sample(sample, system)
    if source is None:
        raise ValueError("the represented point does not own these rows")
    if point.origin is not None and source.proved_point() != point:
        raise ValueError("the exact response proof is not that of this equation")
    if point.basis is not None and source.proved_basis() != point.basis:
        raise ValueError("the independent row basis is not that of this equation")
    if point.projection is not None and (
        point.basis is None
        or source.proved_projection(point.basis) != point.projection
        or source.projected(point, point.projection) != point
    ):
        raise ValueError("the partial response proof is not that of this point and equation")
    gamma = point.rounded()
    try:
        rows, difference = source.terms(point)
    except FloatingPointError as error:
        return system.at_point(gamma, str(error))
    return source.bound_system(system, point, rows, difference)
