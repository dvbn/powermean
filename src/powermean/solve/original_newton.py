"""Damped Newton on original outcomes within the ordinary solver budget."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from powermean.data.retained import OrderSample
from powermean.model.log_partial import ComponentChart, ExactLogProjection
from powermean.model.original_deviance import average_original_deviance
from powermean.model.represented_point import OriginalRows, RepresentedPoint
from powermean.model.rows import RowEvaluation, _immutable
from powermean.model.variance import FloatArray, _finite_result, score_unit
from powermean.solve.assessment import Assessment, certificate_controls
from powermean.solve.certificate import Certificate, assessment, certify
from powermean.solve.line_search import line_search
from powermean.solve.newton_convex import NewtonProblem, NewtonProvider, Solver, _step, absolute_sum
from powermean.solve.newton_trace import (
    AcceptedState, EvaluationCount, NativeReason, NewtonAttempt, Tally, Timing,
)
from powermean.solve.options import SolverOptions
from powermean.solve.point_loss import Budget, EvaluationLimitError, PointLoss
from powermean.solve.reported import ReportedScaleProvider
from powermean.systems.joint import JointSystem, _weighted_moment


@dataclass(frozen=True)
class _Point:
    coordinates: RepresentedPoint
    gamma: FloatArray
    rows: RowEvaluation
    loss: np.float64
    gradient: FloatArray
    equation: JointSystem


@dataclass
class _Search:
    coef: FloatArray
    coef_newton: FloatArray
    raw_prediction: FloatArray
    loss_value: np.float64
    gradient: FloatArray
    gradient_times_newton: np.float64
    use_fallback_lbfgs_solve: bool = False
    coef_old: FloatArray = field(init=False)
    loss_value_old: np.float64 = field(init=False)
    gradient_old: FloatArray = field(init=False)


class _AcceptedRowsLoss(PointLoss):
    """Hand the selected provider the fresh rows at the accepted point."""

    rows: RowEvaluation

    def index(self, raw_prediction: FloatArray) -> FloatArray:
        return self.rows.log_mean

    def _rows(self, y_true: FloatArray, q: FloatArray, raw: FloatArray, *, hold: bool) -> RowEvaluation:
        return self.rows


def _gradient(design: FloatArray, weights: FloatArray, rows: RowEvaluation) -> FloatArray:
    with np.errstate(over="ignore", invalid="ignore"):
        gradient = -_weighted_moment(design, weights, rows.score) / np.sum(weights)
    return _finite_result(gradient, "gradient")


def _evaluate(source: OriginalRows, system: JointSystem, coordinates: RepresentedPoint) -> _Point:
    gamma = coordinates.rounded()
    rows, difference = source.terms(coordinates)
    weights = system.active_weights
    value = average_original_deviance(
        system.active_z, source.log_outcome, difference, rows.observed_curvature, system.variance,
        weights,
    )
    gradient = _gradient(system.active_design, weights, rows)
    equation = source.bound_system(system, coordinates, rows, difference)
    return _Point(coordinates, gamma, rows, value, gradient, equation)


def _update(
    source: OriginalRows, system: JointSystem, point: _Point, direction: FloatArray,
    options: SolverOptions, budget: Budget, tally: Tally,
    *, exact_fit: RepresentedPoint | None, projection: ExactLogProjection | None,
    chart: ComponentChart | None,
) -> _Point | None:
    raw = np.zeros_like(point.rows.log_mean)

    def gradient(at: _Point) -> FloatArray:
        if chart is None:
            return at.gradient
        return _gradient(chart.design, system.active_weights, at.rows)

    current = gradient(point)
    state = _Search(np.zeros_like(direction), direction, raw, point.loss, current,
                    np.float64(current @ direction))
    if not state.gradient_times_newton < 0.0:
        return None
    trial = point

    def evaluate(change: FloatArray, _raw: FloatArray) -> tuple[np.float64, FloatArray]:
        nonlocal trial
        budget.charge("loss_gradient")
        _finite_result(change, "Newton displacement")
        displacement = tuple(map(Fraction, change)) if chart is None else chart.displacement(change)
        coordinates = replace(point.coordinates, projection=None, origin=None, exact=tuple(
            old + revision
            for old, revision in zip(point.coordinates.exact, displacement, strict=True)
        ))
        proved = exact_fit if projection is None else source.projected(coordinates, projection)
        # Use a proved exact representation only for an equivalent Newton
        # trial. Compare displacements so a large coefficient anchor cannot
        # hide a change larger than the provider's proposed step.
        if proved is not None:
            scale = max(map(abs, displacement))
            rounding = Fraction(8 * np.finfo(float).eps * (1 + change.size)) * scale
            distance = max(
                abs(left - right) for left, right in zip(proved.exact, coordinates.exact, strict=True)
            )
            if scale > 0.0 and distance <= rounding:
                coordinates = proved
        trial = _evaluate(source, system, coordinates)
        return trial.loss, gradient(trial)

    accepted = line_search(state, raw, evaluate, options, tally, absolute_sum=absolute_sum)
    return trial if accepted and trial.coordinates != point.coordinates else None


def refine_original(
    system: JointSystem, sample: OrderSample, start: FloatArray, iterations: int, budget: Budget,
    provider: NewtonProvider,
    *, options: SolverOptions, reported: ReportedScaleProvider | None, frequency: bool,
    native_admission: bool = False,
) -> NewtonAttempt | None:
    """Reevaluate and advance the accepted ordinary point within its allowance."""
    source = OriginalRows.from_sample(sample, system)
    if source is None:
        return None
    before = dict(budget.calls)
    wall, cpu = time.perf_counter(), time.process_time()
    coordinates = RepresentedPoint(tuple(map(Fraction, start)))
    chart = None
    try:
        budget.charge("loss_gradient")
        exact_fit = source.proved_point() if iterations else None
        basis = source.proved_basis() if exact_fit is None else None
        coordinates = replace(coordinates, basis=basis)
        if basis is not None and iterations:
            chart = basis.newton_chart(source.design, system.active_design, sample.design.scale)
        projection = source.proved_projection(basis) if basis is not None else None
        proved = exact_fit if projection is None else source.projected(coordinates, projection)
        if proved is not None and proved.exact == coordinates.exact:
            coordinates = proved
        point = _evaluate(source, system, coordinates)
    except (EvaluationLimitError, FloatingPointError) as error:
        # Final certification still checks the original rows at the retained
        # endpoint, including an evaluation failure if they are out of range.
        if isinstance(error, EvaluationLimitError):
            coordinates = replace(coordinates, basis=source.proved_basis())
        return NewtonAttempt(
            start=_immutable(start),
            state=AcceptedState(_immutable(start), None, None, None, coordinates),
            reason="evaluation_limit" if isinstance(error, EvaluationLimitError) else "numerical_breakdown",
            message=str(error),
            iterations=0,
            line_searches=0,
            trials=0,
            refused_trials=0,
            evaluations=EvaluationCount.spent(before, budget.calls),
            warnings=(),
            timing=Timing(time.perf_counter() - wall, time.process_time() - cpu),
            assessment=None if native_admission else Assessment(False, np.nan, np.nan),
        )
    tally = Tally()
    controls = certificate_controls(options)
    reason: NativeReason = "iteration_limit"
    message = ""
    native_tol = options.gradient_tol * score_unit(
        system.active_z, system.active_weights, system.variance,
    )
    threshold = min(native_tol, np.finfo(float).max)
    size = float(np.sum(system.active_weights))
    design = system.active_design if chart is None else chart.design
    problem = NewtonProblem(design, system.active_z, system.active_weights)
    provider_loss = _AcceptedRowsLoss(
        offset=system.active_offset, variance=system.variance, curvature=options.curvature, budget=budget,
    )
    solver: Solver | None = None
    notes: list[str] = []
    checked: Certificate | None = None
    native_decrement = None
    while True:
        if not native_admission:
            checked = certify(
                point.equation, point.gamma, controls,
                reported=reported, frequency=frequency,
            )
            if checked.correction is None:
                reason = "factorization_failure"
                break
            decrement = -0.5 * float(point.gradient @ checked.correction)
            if checked.accepted and np.max(np.abs(point.gradient)) <= threshold and decrement <= threshold:
                reason = "native_stop"
                break
        if native_admission and not np.any(point.gradient):
            reason = "native_stop"
            break
        if tally.steps >= iterations:
            break
        try:
            provider_loss.rows = point.rows
            if solver is None:
                solver = provider.solver(
                    coef=np.zeros_like(start),
                    linear_loss=provider.linear_loss(base_loss=provider_loss, fit_intercept=False),
                    l2_reg_strength=0.0, tol=threshold, max_iter=iterations, n_threads=1, verbose=0,
                )
                solver.setup(X=problem.design, y=problem.z, sample_weight=problem.weights)
            solver.iteration = tally.steps + 1
            solver.use_fallback_lbfgs_solve = False
            solver.update_gradient_hessian(X=problem.design, y=problem.z, sample_weight=problem.weights)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                direction_failure = _step(solver, problem, None, options)
            notes.extend(f"{type(item.message).__name__}: {item.message}" for item in caught)
            if direction_failure is not None:
                reason = direction_failure
                break
            next_point = _update(
                source, system, point, solver.coef_newton, options, budget, tally, exact_fit=exact_fit,
                projection=projection, chart=chart,
            )
        except EvaluationLimitError as error:
            reason, message = "evaluation_limit", str(error)
            break
        except FloatingPointError as error:
            reason, message = "numerical_breakdown", str(error)
            break
        if next_point is None:
            reason = "line_search_failure"
            break
        point = next_point
        tally.steps += 1
        if native_admission:
            # Use the accepted gradient and the actual incoming direction, as
            # the provider does. No fresh final Hessian direction is needed.
            native_decrement = 0.5 * float(solver.coef_newton @ solver.hessian @ solver.coef_newton)
            if np.max(np.abs(point.gradient)) <= threshold and native_decrement <= threshold:
                reason = "native_stop"
                break
    # The search uses the deviance, but the trace retains the original criterion.
    try:
        loss = point.equation.criterion(point.gamma) / size
    except FloatingPointError:
        loss = None
    raw_prediction = point.rows.log_mean - system.active_offset
    raw = _immutable(raw_prediction) if np.isfinite(raw_prediction).all() else None
    return NewtonAttempt(
        start=_immutable(start),
        state=AcceptedState(point.gamma, raw, loss, _immutable(point.gradient), point.coordinates),
        reason=reason,
        message=message,
        iterations=tally.steps,
        line_searches=tally.line_searches,
        trials=tally.trials,
        refused_trials=tally.refused,
        evaluations=EvaluationCount.spent(before, budget.calls),
        warnings=tuple(notes),
        timing=Timing(time.perf_counter()-wall, time.process_time()-cpu),
        assessment=None if checked is None else assessment(checked),
        native_half_decrement=native_decrement,
    )
