"""Accelerated multiway index recovery at fixed, already selected slopes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from powermean.fe.absorb_acceleration import operator_cost
from powermean.fe.absorb_numeric import checked_product, checked_sum, prepare_weights
from powermean.fe.groups import Grouping
from powermean.fe.profile import (
    BUDGET,
    CONVERGED,
    RANGE,
    ProfileResult,
    ProfileState,
    _bound,
    _Counters,
    _Point,
    _result,
    cold_state,
    profile,
)
from powermean.fe.profile_arithmetic import (
    EquationCheck,
    ProfileProblem,
    _checked_active_score,
    _criterion_with_rows,
    _equation_divisors,
    _ExceptionalTotals,
    _profile_rows,
    reconstruct_index,
    required_product,
    required_quotient,
)
from powermean.fe.profile_nb2 import profile_nb2
from powermean.fe.reductions import group_sum
from powermean.model.rows import RowEvaluation
from powermean.model.variance import FloatArray, NB2Variance
from powermean.solve.absorbed_rhs import RHSGuard, solve_rhs
from powermean.solve.absorbed_root_step import (
    INNER_FLOOR,
    INNER_FRACTION,
    MAX_CG,
    MAX_FORCING,
    AbsorptionFailedError,
    _Projector,
)
from powermean.solve.accepted_forcing import AcceptedForcing
from powermean.solve.joint_weighted_metric import JointVector
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.options import SolverOptions
from powermean.solve.profiled_loss import next_tolerance
from powermean.solve.warm_joint_native import NativeProjection
from powermean.systems.joint import _weighted_criterion

_SEARCH = SolverOptions()
_ROUNDOFF = 16 * np.finfo(np.float64).eps


@dataclass(frozen=True, slots=True)
class _Origin:
    point: _Point
    rows: RowEvaluation
    right: FloatArray


class _DirectionBudgetError(Exception):
    """The checked inner direction exhausted its allotted work."""


def _evaluate(problem: ProfileProblem, point: _Point, counters: _Counters) -> _Origin:
    """Share the checked weighted score with the next absorbed direction."""
    counters.count("checks_attempted")
    rows = _profile_rows(problem, point.index)
    score = _checked_active_score(problem.z, point.index, rows.score)
    right = required_product(problem.prepared.weights, score)
    errors = []
    for block, divisor in zip(
        problem.grouping.blocks, _equation_divisors(problem), strict=True,
    ):
        sums = group_sum(right, block.codes, block.n_levels)
        errors.append(
            divisor.divide(sums) if isinstance(divisor, _ExceptionalTotals)
            else required_quotient(sums, divisor)
        )
    check = EquationCheck(tuple(errors), max(float(np.abs(e).max()) for e in errors))
    counters.count("checks_completed")
    return _Origin(_Point(point.coefficients, point.index, check, ""), rows, right)


def _value(problem: ProfileProblem, origin: _Origin) -> float:
    terms = _criterion_with_rows(problem, origin.point.index, origin.rows)
    return _weighted_criterion(problem.prepared.weights, terms)


class _PositiveDirections:
    """Checked existing full-RHS solves for nonnegative observed curvature."""

    def __init__(self, problem: ProfileProblem, options: AbsorbedOptions) -> None:
        self.options = options
        self.forcing = AcceptedForcing()
        self.tolerance = options.absorb_tol_start
        self.guard = None
        divisors = _equation_divisors(problem)
        if all(isinstance(value, np.ndarray) for value in divisors):
            minimum = min(
                float(value.min()) for value in divisors
                if isinstance(value, np.ndarray)
            )
            total = float(problem.prepared.weights.sum())
            # The native shortcut divides by total raw weight. The outer check
            # divides by each level's divisor. Its guard must imply the stricter
            # outer bound even for the smallest level.
            native_tolerance = 0.5 * options.profile_tol * (minimum / total)
            if math.isfinite(native_tolerance) and native_tolerance > 0:
                self.guard = RHSGuard(options.absorb_tol_final, total, native_tolerance)

    def direction(
        self, origin: _Origin, grouping: Grouping, curvature: FloatArray,
    ) -> JointVector:
        check, options = origin.point.check, self.options
        assert check is not None
        assert self.guard is not None
        self.tolerance = next_tolerance(
            self.tolerance, check.maximum,
            start=options.absorb_tol_start, final=options.absorb_tol_final,
        )
        eta = max(
            self.forcing.issue(check, np.asarray([check.maximum])),
            0.5 * options.profile_tol / check.maximum,
        )
        direction = solve_rhs(
            origin.right, prepare_weights(grouping, curvature),
            tolerance=self.tolerance, forcing=eta, guard=self.guard,
            max_sweeps=options.absorb_max_sweeps,
            acceleration=options.absorb_acceleration,
        )
        if not direction.converged:
            reason = f"the recovery RHS ended {direction.status}: {direction.reason}"
            if direction.status == BUDGET:
                raise _DirectionBudgetError(reason)
            raise AbsorptionFailedError(reason)
        return JointVector(direction.h, np.empty(0), list(direction.alpha))


def _signed_direction(
    projector: _Projector,
    right: FloatArray,
    curvature: FloatArray,
    value: float,
    floor: float,
) -> tuple[JointVector, float]:
    """Specialize absorbed_root_step.absorbed_step to return full block increments.

    Keep the estimate's Fisher preconditioner, signed-curvature test and flexible
    CG rule. Prediction already uses the full block layout and needs no basis or
    conversion to independent certificate coordinates.
    """
    weights = projector.weights
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        start = projector.project(right / weights)
    gz0 = float(np.dot(right, start.index))
    if not math.isfinite(gz0) or gz0 <= 0:
        return start, MAX_FORCING
    eta = min(MAX_FORCING, max(floor, (gz0 / max(abs(value), gz0)) ** 0.25))
    projector.relative = max(INNER_FLOOR, INNER_FRACTION * eta)
    x = JointVector(
        np.zeros_like(right), np.zeros_like(start.slopes),
        [np.zeros_like(e) for e in start.effects],
    )
    g, p, gz = right.copy(), start, gz0
    for _ in range(MAX_CG):
        cp = curvature * p.index
        php = float(np.dot(p.index, cp))
        if not math.isfinite(php) or php <= 0:
            return start, eta
        alpha = gz / php
        x = x.axpy(alpha, p)
        old, g = g, g - alpha * cp
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = projector.project(g / weights)
        gz_new = float(np.dot(g, z.index))
        if not math.isfinite(gz_new):
            return start, eta
        if gz_new <= (eta * eta) * gz0:
            break
        beta = max(0.0, (gz_new - float(np.dot(old, z.index))) / gz)
        p = z.axpy(beta, p)
        gz = gz_new
    return x, eta


def _direction(
    origin: _Origin,
    problem: ProfileProblem,
    native: NativeProjection,
    design: FloatArray,
    controls: AbsorbedOptions,
    *,
    positive_directions: _PositiveDirections,
    value: float,
    previous: float,
) -> tuple[JointVector, float]:
    weights = problem.prepared.weights
    curvature = checked_product(
        weights, origin.rows.observed_curvature, "recovery curvature",
    )
    if positive_directions.guard is not None and (curvature > 0).all():
        step = positive_directions.direction(origin, problem.grouping, curvature)
        return step, previous
    metric = checked_product(
        weights, origin.rows.fisher_curvature, "recovery information",
    )
    projector = _Projector(design, problem.grouping, metric, controls, native=native)
    projector.relative = max(INNER_FLOOR, INNER_FRACTION * previous)
    check = origin.point.check
    assert check is not None
    floor = 0.5 * controls.profile_tol / check.maximum
    return _signed_direction(projector, origin.right, curvature, value, floor)


def _search(
    problem: ProfileProblem,
    origin: _Origin,
    value: float,
    direction: JointVector,
    counters: _Counters,
) -> tuple[_Origin, float]:
    decrement = float(np.dot(origin.right, direction.index))
    if not math.isfinite(decrement) or decrement <= 0:
        raise FloatingPointError(
            "the recovery direction does not decrease the criterion",
        )
    initial = origin.point.check
    assert initial is not None
    initial_size = sum(float(np.abs(e).sum()) for e in initial.errors)
    fraction = 1.0
    for _ in range(_SEARCH.max_backtracks):
        try:
            coefficients = tuple(
                checked_sum(old, fraction * change, "recovery coefficients")
                for old, change in zip(
                    origin.point.coefficients, direction.effects, strict=True,
                )
            )
            index = reconstruct_index(problem, coefficients)
            trial = _evaluate(problem, _Point(coefficients, index, None, ""), counters)
            loss = _value(problem, trial)
        except FloatingPointError:
            fraction *= _SEARCH.backtrack_factor
            continue
        difference = loss - value
        if difference <= -fraction * _SEARCH.armijo * decrement:
            return trial, loss
        if abs(difference) <= abs(value) * _ROUNDOFF:
            check = trial.point.check
            assert check is not None
            if sum(float(np.abs(e).sum()) for e in check.errors) < initial_size:
                return trial, loss
        fraction *= _SEARCH.backtrack_factor
    raise FloatingPointError("the recovery line search found no acceptable step")


def recover_profile(
    problem: ProfileProblem, *, state: ProfileState | None, controls: AbsorbedOptions,
) -> ProfileResult:
    """Keep simple profiles and accelerate eligible fixed-slope multiway recovery."""
    tolerance, budget = controls.profile_tol, controls.profile_max_sweeps
    nb2 = isinstance(problem.variance, NB2Variance)
    blocks = len(problem.grouping.blocks)
    if (
        blocks < 2
        or not problem._all_active
        or not controls.absorb_acceleration
        # Keep the original profile when no symmetric operator can start.
        or controls.absorb_max_sweeps < operator_cost(blocks)[0]
        or (nb2 and problem.variance.kappa == 0)
    ):
        if nb2:
            return profile_nb2(
                problem, tolerance=tolerance, max_sweeps=budget, state=state,
            ).profile
        return profile(problem, tolerance=tolerance, max_sweeps=budget, state=state)

    start = cold_state(problem.grouping) if state is None else _bound(state, problem)
    counters = _Counters()
    coefficients = start.coefficients
    point = _Point(coefficients, reconstruct_index(problem, coefficients), None, "")

    def finish(status: str, reason: str = "") -> ProfileResult:
        return _result(
            point, status, reason, problem=problem, start=start,
            controls=(tolerance, budget), counters=counters,
        )

    try:
        origin = _evaluate(problem, point, counters)
        point = origin.point
        assert point.check is not None
        if point.check.passing(tolerance):
            return finish(CONVERGED)
        if not (origin.rows.fisher_curvature > 0).all():
            # The original projector requires strictly positive information.
            if nb2:
                return profile_nb2(
                    problem, tolerance=tolerance, max_sweeps=budget, state=start,
                ).profile
            return profile(problem, tolerance=tolerance, max_sweeps=budget, state=start)
        value = _value(problem, origin)
        design = np.empty((problem.n_rows, 0))
        native = NativeProjection(problem.grouping, ())
        positive_directions = _PositiveDirections(problem, controls)
        previous = MAX_FORCING
        for _ in range(budget):
            counters.count("sweeps_attempted")
            direction, previous = _direction(
                origin, problem, native, design, controls,
                positive_directions=positive_directions, value=value, previous=previous,
            )
            origin, value = _search(problem, origin, value, direction, counters)
            point = origin.point
            counters.count("sweeps_completed")
            assert point.check is not None
            if point.check.passing(tolerance):
                return finish(CONVERGED)
    except (FloatingPointError, AbsorptionFailedError, _DirectionBudgetError) as error:
        status = BUDGET if isinstance(error, _DirectionBudgetError) else RANGE
        return finish(status, str(error))
    return finish(BUDGET, f"the recovery step budget of {budget} is exhausted")
