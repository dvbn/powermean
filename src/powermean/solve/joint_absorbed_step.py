"""Checked joint Newton actions with one positive absorbed metric.

X is projected once, and its slope-only Gram is factored once. A row response
offers the same weighted native solver, with the original grouped FE RHS check.
The matrix-free grouped solve covers arbitrary normal RHSs and declined row
offers. No FE system is factored. Original normal residuals drive bounded linear
correction and final acceptance.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from typing import cast

import numpy as np

from powermean.fe.absorb import AbsorptionResult, AbsorptionState
from powermean.fe.absorb_acceleration import Work
from powermean.fe.absorb_numeric import (
    PreparedWeights,
    checked_difference,
    checked_product,
    checked_quotient,
    checked_sum,
    group_sums,
)
from powermean.fe.certificate_basis import (
    CertificateBasis,
    embed,
    lift,
    positive_support,
)
from powermean.fe.certificate_coordinates import coordinates
from powermean.fe.reductions import immutable_array
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve import absorbed_rhs as rhs
from powermean.solve import joint_weighted_metric as weighted
from powermean.solve.absorbed_certificate_geometry import moment
from powermean.solve.joint_coordinates import CoordinateMap
from powermean.solve.reduced_joint_direction import safe_curvature_range
from powermean.solve.warm_joint_native import NativeProjection, NativeWork
from powermean.solve.warm_joint_projection import SlopeControls, _slopes
from powermean.systems.profiled import _slope_state

_EPS = float(np.finfo(np.float64).eps)
_MAX_CORRECTIONS = 3
_DUAL_ALLOCATION = 1.0 / 8.0

DualWork = weighted.DualWork
_DualNuisance = weighted._DualNuisance


@dataclass(frozen=True, eq=False)
class JointStep:
    """Canonical parameter and row-index changes, not a regularity verdict."""

    solved: FloatArray
    change: FloatArray


@dataclass(frozen=True)
class JointWork:
    """Original slope projection and dual work; missing telemetry is unknown."""

    native: NativeWork
    slopes: Work
    dual: DualWork


@dataclass(frozen=True, eq=False)
class JointOffer:
    """An accepted action or decline, preserving attempted numerical work."""

    step: JointStep | None
    work: JointWork | None
    reason: str = ""
    state: AbsorptionState | None = None
    projection: AbsorptionResult | None = None
    gram: FloatArray | None = None


def _total(prepared: PreparedWeights, values: FloatArray) -> FloatArray:
    codes = cast("IndexArray", vars(prepared)["_zero_codes"])
    found: FloatArray = group_sums(values, codes, 1)[0]
    return found


class _JacobiBound:
    """Original full-joint units, score and peak retained through all corrections."""

    def __init__(
        self,
        design: FloatArray,
        basis: CertificateBasis,
        prepared: PreparedWeights,
        b: FloatArray,
        tolerance: float,
        *,
        forcing: float | None = None,
        score: FloatArray | None = None,
    ) -> None:
        self.design, self.basis, self.prepared = design, basis, prepared
        k = design.shape[1]
        diagonal = np.empty(k + basis.n_kept)
        if k:
            weighted = checked_product(prepared.weights[:, None], design)
            diagonal[:k] = _total(prepared, checked_product(design, weighted))
        for position, total in zip(basis.positions, prepared.totals, strict=True):
            kept = position >= 0
            diagonal[k + position[kept]] = total[kept]
        if (
            not np.isfinite(diagonal).all()
            or (diagonal < np.finfo(np.float64).tiny).any()
        ):
            raise FloatingPointError(
                "the joint Jacobi scale is outside the normal range"
            )
        self.scale = np.sqrt(diagonal)
        self.normal = moment(design, b, basis) if score is None else score
        self.right = checked_quotient(self.normal, self.scale)
        self.peak = float(np.max(np.abs(self.right)))
        self.ceiling = min(tolerance, 512 * _EPS) * self.peak
        self.forcing = None if forcing is None else rhs._forcing(forcing)
        self.goals: FloatArray | None = None
        if self.forcing is not None:
            self.goals = np.full_like(self.scale, self.forcing * self.peak)
            self.goals[k:] = np.minimum(self.goals[k:], tolerance * self.scale[k:])
        if self.forcing is None and self.peak and not self.ceiling:
            raise FloatingPointError("the joint residual target is not representable")

    def check(self, change: FloatArray) -> tuple[bool, FloatArray | None]:
        """Fresh original action; corrective RHS stays in grouped normal units."""
        actual = moment(
            self.design, checked_product(self.prepared.weights, change), self.basis
        )
        achieved = checked_quotient(actual, self.scale)
        error = np.abs(achieved - self.right)
        maximum = float(np.max(error))
        passing = maximum <= self.ceiling
        if self.goals is not None:
            assert self.forcing is not None
            passing = bool(
                rhs.within_forcing(maximum, self.forcing, self.peak)
                and np.all(error <= self.goals)
            )
        if passing:
            return True, None
        return False, checked_difference(self.normal, actual)


class _JointMetric:
    """One point's X projection, Gram, native row offers and grouped fallback."""

    def __init__(  # noqa: PLR0913 - one original metric and its checked controls.
        self,
        native: NativeProjection,
        design: FloatArray,
        basis: CertificateBasis,
        prepared: PreparedWeights,
        *,
        bound: _JacobiBound,
        tolerance: float,
        max_sweeps: int,
        acceleration: bool,
        seed: AbsorptionState | None = None,
        coordinate_map: CoordinateMap | None = None,
        projection: AbsorptionResult | None = None,
        gram: FloatArray | None = None,
    ) -> None:
        controls = SlopeControls(
            rhs._tolerance(tolerance), rhs._budget(max_sweeps), rhs._flag(acceleration)
        )
        self.metric = weighted.WeightedJointMetric(native, design, prepared)
        self.step = self.metric.step
        if projection is None:
            self.slopes, self.refusal = _slopes(self.step, design, prepared, controls, seed)
        else:
            self.slopes, self.refusal = projection, ""
        self.reused_projection = projection is not None
        k = design.shape[1]
        self.actions = weighted.GroupedJointAction(
            self.metric,
            basis,
            bound.scale[k:],
            tolerance=controls.tolerance,
            max_sweeps=controls.max_sweeps,
            acceleration=controls.acceleration,
            goals=(None if bound.goals is None else _DUAL_ALLOCATION * bound.goals[k:]),
            coordinate_map=coordinates if coordinate_map is None else coordinate_map,
        )
        self.dual = self.actions.dual
        if k and self.slopes is not None and self.slopes.converged:
            self.metric.bind_slopes(
                self.slopes.residual, self.slopes.state.coefficients, gram=gram
            )

    def initial_action(self, normal: FloatArray, b: FloatArray) -> FloatArray:
        return self.actions.initial_action(normal, b)

    def action(
        self, normal: FloatArray, *, row_score: FloatArray | None = None
    ) -> FloatArray:
        return self.actions.action(normal, row_score=row_score)

    def work(self) -> JointWork | None:
        try:
            s = self.slopes
            original = (
                Work()
                if s is None or self.reused_projection
                else Work(s.sweeps, s.visits, s.operators, s.diagnostic_passes)
            )
            return JointWork(self.step.work(self.refusal), original, self.dual.work())
        except (MemoryError, AttributeError, TypeError, ValueError, RuntimeError):
            return None


def solve(  # noqa: PLR0913 - original equation, controls and accepted warm seed.
    native: NativeProjection,
    design: FloatArray,
    basis: CertificateBasis,
    prepared: PreparedWeights,
    b: FloatArray,
    *,
    tolerance: float,
    max_sweeps: int,
    acceleration: bool,
    forcing: float | None = None,
    seed: AbsorptionState | None = None,
    coordinate_map: CoordinateMap | None = None,
    projection: AbsorptionResult | None = None,
    gram: FloatArray | None = None,
    score: FloatArray | None = None,
) -> JointOffer:
    """Offer the full Newton equation with fresh original residual checks.

    With an accepted-origin forcing factor the direction uses the full Jacobi
    relative bound intersected with the caller's FE mean ceiling. This is not
    D74's nuisance norm. Without forcing, strict operator accuracy is unchanged.

    The current native solver has diagonal preconditioning. Every row proposal
    must pass the original grouped equation; the grouped fallback uses symmetric
    block-mean walks and no factor. Three corrections are a bounded offer;
    failure retains the caller's base fallback.
    """
    empty = JointWork(NativeWork(0, (), None), Work(), DualWork())
    zero_curvature = bool((prepared.weights == 0).any())
    if zero_curvature and not positive_support(basis, prepared.weights > 0).full:
        return JointOffer(None, empty, "the current FE curvature lacks full support")
    bound = _JacobiBound(
        design, basis, prepared, b, tolerance, forcing=forcing, score=score
    )
    if not bound.peak:
        return JointOffer(
            JointStep(
                immutable_array(np.zeros(design.shape[1] + basis.n_kept)),
                immutable_array(np.zeros(design.shape[0])),
            ),
            empty,
        )
    if not safe_curvature_range(prepared.weights):
        return JointOffer(None, empty, "the iterative curvature range check failed")
    point = _JointMetric(
        native,
        design,
        basis,
        prepared,
        bound=bound,
        tolerance=tolerance,
        max_sweeps=max_sweeps,
        acceleration=acceleration,
        seed=seed,
        coordinate_map=coordinate_map,
        projection=projection,
        gram=gram,
    )
    if point.slopes is not None and not point.slopes.converged:
        return JointOffer(None, point.work(), point.slopes.reason)
    k = design.shape[1]
    try:
        residual = bound.normal
        row_score: FloatArray | None = b
        solved: FloatArray | None = None
        for _ in range(_MAX_CORRECTIONS + 1):
            increment = (
                point.initial_action(residual, b)
                if solved is None
                else point.action(residual, row_score=row_score)
            )
            updated = increment if solved is None else checked_sum(solved, increment)
            if solved is not None and np.array_equal(updated, solved):
                return JointOffer(
                    None, point.work(), "the residual correction cannot advance"
                )
            solved = updated
            with np.errstate(over="raise", invalid="raise"):
                change = design @ solved[:k] + lift(basis, embed(basis, solved[k:]))
            if not np.isfinite(change).all():
                raise FloatingPointError(
                    "the absorbed index change is not representable"
                )
            passed, fresh = bound.check(change)
            if passed:
                state = None
                if not zero_curvature and point.slopes is not None:
                    # A future warm start is optional; this action passed.
                    with suppress(MemoryError):
                        state = _slope_state(point.slopes)
                return JointOffer(
                    JointStep(immutable_array(solved), immutable_array(change)),
                    point.work(),
                    state=state,
                    projection=point.slopes,
                    gram=None if point.metric.small is None else point.metric.small.gram,
                )
            assert fresh is not None
            residual = fresh
            # This may lose a cancellation remainder. It is only a native
            # proposal: the original grouped residual above remains the RHS,
            # and the unchanged grouped CG is available on a failed check.
            row_score = None
            if point.actions._native_rows:
                with suppress(FloatingPointError, MemoryError):
                    row_score = checked_difference(
                        b, checked_product(prepared.weights, change)
                    )
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
        return JointOffer(None, point.work(), str(error))
    return JointOffer(
        None, point.work(), "the original joint residual bound was not met"
    )
