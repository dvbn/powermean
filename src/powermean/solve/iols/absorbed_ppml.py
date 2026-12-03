"""Safeguarded variable-step Phase 2 for the isolated joint PPML engine."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from time import perf_counter

import numpy as np
from scipy import linalg

from powermean.fe import absorb_direct
from powermean.model.original_deviance import _power_tail
from powermean.model.rows import RowEvaluation, evaluate_criterion, evaluate_rows
from powermean.model.variance import FloatArray
from powermean.solve.iols.absorbed_cells import _TWO_WAY_DENSE_LIMIT
from powermean.solve.iols.absorbed_equation import Equation, Point, maximum
from powermean.solve.iols.absorbed_projection import EffectSpace, ModelSpace
from powermean.solve.iols.absorbed_schur import SparseScoreProjection
from powermean.solve.iols.kernel_grid import (
    _SLOW_CONTRACTION_RATE,
    _adapt_anderson_m,
    _windowed_contraction_rate,
)
from powermean.solve.iols.options import IolsOptions
from powermean.solve.options import SolverOptions

_EPS = np.finfo(float).eps
_ANCHOR_WINDOW = 10


@dataclass
class _Iterate:
    state: FloatArray
    base: FloatArray
    index: FloatArray
    rows: RowEvaluation | None = None
    strict_descent: bool = False

    @classmethod
    def at(cls, equation: Equation, state: FloatArray) -> _Iterate:
        base = equation.offset + equation.space.lift(state)
        index = equation.profile_index(base.copy()) if equation.profile else base
        return cls(state, base, index)

    def evaluate(self, equation: Equation) -> RowEvaluation:
        if self.rows is None:
            self.rows = evaluate_rows(equation.z, self.index, variance=equation.variance)
        return self.rows


def _anderson(current, direction, scalar, history, depth, *, ready):
    history.append((current, direction))
    if len(history) > depth + 1:
        history.pop(0)
    if len(history) < 2 or not ready:
        return None
    try:
        with np.errstate(over="raise", invalid="raise"):
            previous = history[:-1]
            differences = np.column_stack([direction - old for _, old in previous])
            if not np.isfinite(differences).all():
                return None
            gamma = linalg.lstsq(differences, direction, check_finite=False)[0]
            plain = current + scalar * direction
            trial = plain.copy()
            for g, (state, delta) in zip(gamma, previous, strict=True):
                trial += g * ((state + scalar * delta) - plain)
    except (FloatingPointError, linalg.LinAlgError):
        return None
    return trial if np.isfinite(trial).all() else None


class _Search:
    """Line-search data at one accepted point, shared by its trial displacements."""

    def __init__(self, equation, current, controls):
        self.eq, self.current, self.controls = equation, current, controls
        rows = current.evaluate(equation)
        self.score = equation.weight * rows.score
        self.metric = equation.weight * rows.observed_curvature
        self.mass = None
        if equation.profile:
            mass = np.bincount(equation.group, self.metric)
            if not np.all(np.isfinite(mass) & (mass > 0)):
                raise FloatingPointError("inadmissible profiled PPML curvature masses")
            self.mass = mass
        self.tie_ceiling = self.tie_norm = None

    def direction(self, lifted):
        if self.mass is None:
            return lifted
        group = self.eq.group
        average = np.bincount(group, self.metric * lifted) / self.mass
        return lifted - average[group]

    def conjugate_trial(self, direction, lifted, tangent, previous):
        """Conjugate with the last accepted search ray in the current profile."""
        prior_direction, prior_lift = previous
        with np.errstate(over="ignore", invalid="ignore"):
            prior_tangent = self.direction(prior_lift)
            weighted_prior = self.metric * prior_tangent
            denominator = float(prior_tangent @ weighted_prior)
            cross = float(tangent @ weighted_prior)
        del weighted_prior
        if not (isfinite(denominator) and denominator > 0 and isfinite(cross)):
            return None
        mix = -cross / denominator
        if not isfinite(mix) or mix == 0:
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            combined_tangent = mix * prior_tangent
            combined_tangent += tangent
            gain = float(self.score @ combined_tangent)
            curvature = float(self.metric @ (combined_tangent * combined_tangent))
        del prior_tangent, combined_tangent
        if not (isfinite(gain) and gain > 0 and isfinite(curvature) and curvature > 0):
            return None
        scale = gain / curvature
        if not isfinite(scale) or scale <= 0:
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            combined = direction + mix * prior_direction
            state = self.current.state + scale * combined
        offer = self.trial(state, scale * gain)
        if offer is None:
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            combined_lift = lifted + mix * prior_lift
        if not np.isfinite(combined_lift).all():
            return None
        return offer, (combined, combined_lift)

    def _norm(self, score):
        space = self.eq.space
        return float(
            np.abs(space.x.T @ score).sum()
            + sum(np.abs(np.bincount(code, score)).sum() for code in space.effects.groups)
        )

    def _loss_change(self, step):
        # The PPML loss difference at the *represented* additive index.
        with np.errstate(over="ignore", invalid="ignore"):
            tail = np.expm1(step) - step
            near = np.abs(step) <= 2**-12
            small = step[near]
            tail[near] = small * small * (
                .5 + small * (1 / 6 + small * (1 / 24 + small / 120))
            )
            row_change = self.metric * tail - self.score * step
        if not np.isfinite(row_change).all() or np.any(self.metric < np.finfo(float).tiny):
            row_change = (
                _power_tail(self.eq.logw + self.current.index, step, 1.)
                - self.score * step
            )
        return row_change

    def trial(self, state, decrement):
        if not np.isfinite(decrement) or decrement <= 0 or not np.isfinite(state).all():
            return None
        try:
            proposed = _Iterate.at(self.eq, state)
            change = self._loss_change(proposed.index - self.current.index)
            if not np.isfinite(change).all():
                return None
            with np.errstate(over="raise", invalid="raise"):
                bound = -self.controls.armijo * decrement
                total = float(np.sum(change))
                # Bound the floating-point reduction before deciding close calls.
                slack = (8 * len(change) * _EPS) * float(np.sum(np.abs(change)))
            if not (isfinite(total) and isfinite(slack)):
                return None
            upper = total + slack
            if upper <= bound:
                proposed.strict_descent = upper < 0
                return proposed
            exact = None
            if total - slack <= bound:
                exact = fsum(change)
                if not isfinite(exact):
                    return None
                if exact <= bound:
                    proposed.strict_descent = exact < 0
                    return proposed
            if self.tie_ceiling is None:
                loss = self.eq.weight @ evaluate_criterion(
                    self.eq.z, self.current.index, variance=self.eq.variance,
                )
                self.tie_ceiling = 16 * _EPS * abs(float(loss))
            if not np.isfinite(self.tie_ceiling):
                return None
            if abs(total) - slack > self.tie_ceiling:
                return None
            if exact is None:
                exact = fsum(change)
            if not isfinite(exact) or abs(exact) > self.tie_ceiling:
                return None
            if self.tie_norm is None:
                self.tie_norm = self._norm(self.score)
            score = self.eq.weight * proposed.evaluate(self.eq).score
            if self._norm(score) < self.tie_norm:
                return proposed
        except (FloatingPointError, OverflowError):
            return None
        return None


def _trial_map(equation, trial, reference):
    """Keep the nonlinear origin's native score seed until the trial is accepted."""
    seeds = equation.space.effects._native_seeds
    origin = seeds.get("score")
    try:
        delta = equation.step(trial.state, reference, False, base=trial.base, index=trial.index)
        if not np.isfinite(delta).all():
            raise FloatingPointError("nonfinite fixed-reference PPML map")
        return delta, seeds.get("score")
    finally:
        _promote_seed(seeds, origin)


def _promote_seed(seeds, value):
    if value is None:
        seeds.pop("score", None)
    else:
        seeds["score"] = value


def _admit_trial_map(equation, current, offer, alpha, direction, *, allow_strict):
    if offer is None:
        return None
    try:
        delta, seed = _trial_map(equation, offer, alpha)
        accepted = (allow_strict and offer.strict_descent) or (
            linalg.norm(delta / alpha) < 1.1 * linalg.norm(direction)
        )
    except (FloatingPointError, ValueError):
        return None
    if accepted and not np.array_equal(offer.state, current.state):
        _promote_seed(equation.space.effects._native_seeds, seed)
        return delta
    return None


class _FrozenMetric:
    """One bounded auxiliary weighted projection for a slow automatic fit."""

    def __init__(self, sparse_layout=None):
        self.attempted = False
        self.norms = []
        self.space = self.mean = self.anchor_state = None
        self.anchor_index = None
        self.sparse = sparse_layout is not None
        self.sparse_layout = sparse_layout

    @classmethod
    def eligible(cls, case_space):
        effects = case_space.effects
        graph = effects.cell_graph
        n, k = case_space.design.shape
        entries = 4 * n * k + 6 * n + k * k
        if effects.disconnected is not None:
            layout = graph.components
            # Count both factors and the slope maps, QR work and row buffers.
            entries += layout.retained_entries + layout.setup_entries
            return cls() if entries <= 4 * _TWO_WAY_DENSE_LIMIT else None
        if (
            graph is not None and graph.sparse_score is not None and effects.commuting is None
            and sum(map(len, effects.mass)) - graph.rank == 1
            and 8 * entries <= absorb_direct.MAX_FACTOR_BYTES
        ):
            # Bound the additional row and slope buffers separately from LU.
            return cls(sparse_layout=graph.sparse_score)
        return None

    def release(self):
        self.space = self.mean = self.anchor_state = self.anchor_index = None
        self.norms.clear()

    def observe(self, equation, current, norm, advances):
        if self.attempted or (self.sparse and equation.space.effects._sparse_score is None):
            return
        self.norms.append(norm)
        if len(self.norms) > _ANCHOR_WINDOW + 1:
            self.norms.pop(0)
        if advances and advances % _ANCHOR_WINDOW == 0 and (
            _windowed_contraction_rate(self.norms, _ANCHOR_WINDOW) >= _SLOW_CONTRACTION_RATE
        ):
            self.prepare(equation, current)

    def prepare(self, equation, current):
        self.attempted = True
        self.norms.clear()
        space, effects = equation.space, equation.space.effects
        mean = current.evaluate(equation).observed_curvature
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            weight = equation.weight * mean
        if not np.all(np.isfinite(weight) & (weight > 0)):
            self.sparse_layout = None
            return
        try:
            if self.sparse:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    anchored = self._sparse_space(space, weight)
            else:
                weighted = EffectSpace(
                    effects.groups, weight, allow_fast=effects.allow_fast, factor_fe=True,
                    cell_graph=effects.cell_graph,
                )
                weighted.admit_component_factors()
                if weighted.disconnected is None:
                    return
                anchored = ModelSpace(space.x, weighted, normalized=(space.design, space.sd))
        except (ArithmeticError, linalg.LinAlgError, ValueError, MemoryError):
            return
        except (RuntimeError, Warning):
            if not self.sparse:
                raise
            return
        if anchored is None:
            return
        self.space, self.mean, self.anchor_state = anchored, mean, current.state
        if self.sparse:
            self.anchor_index = current.index

    def _sparse_space(self, space, weight):
        effects = space.effects
        case_factor = effects._sparse_score
        layout, self.sparse_layout = self.sparse_layout, None
        if case_factor is None:
            return None
        request_left = absorb_direct.MAX_FACTOR_BYTES - case_factor.system.request_estimate
        if request_left <= 0:
            return None
        weighted = EffectSpace(
            effects.groups, weight, allow_fast=effects.allow_fast, factor_fe=True,
            cell_graph=effects.cell_graph,
        )
        if not weighted._factor_weights_valid():
            return None
        weighted._sparse_score = SparseScoreProjection.prepare(
            layout, weighted.mass, weight, request_limit=request_left,
        )
        if weighted._sparse_score is None:
            return None
        return ModelSpace(
            space.x, weighted, normalized=(space.design, space.sd),
            design_projection=weighted.refined_sparse_design,
        )

    def trial(self, equation, current, search):
        if self.space is None or np.array_equal(current.state, self.anchor_state):
            return None
        case = equation.space
        if self.sparse:
            case_factor = case.effects._sparse_score
            if case_factor is None:
                self.release()
                return None
            if np.array_equal(current.index, self.anchor_index):
                return None
        # This auxiliary action consumes the same phase allowance on any exit.
        equation.evaluations += 1
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                rhs = current.rows.score / self.mean
                direction = self.space.project(rhs, role="frozen metric")
                levels = direction[case.k:]
                if self.sparse:
                    case_factor.to_gauge(levels)
                else:
                    case.effects.disconnected.to_gauge(levels, case.effects.bounds[1])
                direction = equation.centered(direction)
                lifted = case.lift(direction)
                tangent = search.direction(lifted)
                gain = float(search.score @ tangent)
                curvature = float(search.metric @ (tangent * tangent))
                if not (isfinite(gain) and gain > 0 and isfinite(curvature) and curvature > 0):
                    return None
                scalar = gain / curvature
                offer = search.trial(current.state + scalar * direction, scalar * gain)
        except (ArithmeticError, linalg.LinAlgError, ValueError, MemoryError):
            if self.sparse:
                self.release()
            return None
        return None if offer is None else (offer, (direction, lifted))


def _confirm(equation, current, reference_map, alpha, options, controls, certify):
    slope, level = equation.moments(current.evaluate(equation))
    if not (slope <= controls.gradient_tol and level <= controls.tol):
        return None
    trial = _Iterate.at(equation, current.state + reference_map)
    confirmed, seed = _trial_map(equation, trial, alpha)
    if not maximum(confirmed) <= 10 * options.eps:
        return None
    try:
        point = equation.assess(
            trial.state, controls, options.eps, index=trial.index, rows=trial.evaluate(equation),
        )
    except ArithmeticError:
        return None
    if certify is not None and not certify(point):
        return None
    _promote_seed(equation.space.effects._native_seeds, seed)
    return point


def _attempt(
    equation, current, alpha, options, controls, limit, certify, *, conjugate=False, frozen=None,
):
    depth = 0 if conjugate else options.anderson_m
    scalar = alpha
    history, norms = [], []
    cached = None
    previous = None
    confirm_endpoint = certify
    if frozen is not None and certify is not None:
        def confirm_endpoint(point):
            frozen.release()
            return certify(point)
    try:
        for advances in range(options.stopcrit + 1):
            if cached is None:
                if equation.evaluations >= limit:
                    break
                cached, seed = _trial_map(equation, current, alpha)
                _promote_seed(equation.space.effects._native_seeds, seed)
            norm = maximum(cached)
            if norm <= options.eps and equation.evaluations < limit:
                point = _confirm(
                    equation, current, cached, alpha, options, controls, confirm_endpoint,
                )
                if point is not None:
                    return point, current
            if advances >= options.stopcrit or equation.evaluations >= limit:
                break
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                direction = cached / alpha
            search = _Search(equation, current, controls)
            if frozen is not None and equation.evaluations + 1 < limit:
                frozen.observe(equation, current, norm, advances)
                proposal = frozen.trial(equation, current, search)
                if proposal is not None:
                    offer, proposed_direction = proposal
                    next_map = _admit_trial_map(
                        equation, current, offer, alpha, direction, allow_strict=True,
                    )
                    if next_map is not None:
                        current, cached, previous = offer, next_map, proposed_direction
                        continue
                if equation.evaluations >= limit:
                    break
            lifted = equation.space.lift(direction)
            tangent = search.direction(lifted)
            gain = float(search.score @ tangent)
            curvature = float(search.metric @ (tangent * tangent))
            if not np.isfinite(gain) or gain <= 0:
                break
            estimate = gain / curvature if np.isfinite(curvature) and curvature > 0 else scalar
            scalar = estimate if np.isfinite(estimate) and estimate > 0 else scalar
            cached = None
            trial = None
            offer = None
            next_direction = (direction, lifted) if conjugate else None
            offered_direction = None
            if previous is not None:
                proposal = search.conjugate_trial(direction, lifted, tangent, previous)
                if proposal is not None:
                    offer, offered_direction = proposal
            elif depth:
                if equation.profile:
                    centered = lifted - (
                        np.bincount(equation.group, equation.weight * lifted) / equation.mass
                    )[equation.group]
                else:
                    centered = lifted
                norms.append(float(np.sqrt((equation.weight @ (centered * centered))
                                           / equation.weight.sum()) / equation.unit))
                if len(norms) > 11:
                    norms.pop(0)
                if (advances + 1) % 10 == 0:
                    depth = _adapt_anderson_m(depth, _windowed_contraction_rate(norms))
                mixed = _anderson(current.state, direction, scalar, history, depth,
                                  ready=advances > options.anderson_m)
                if mixed is not None:
                    tangent = search.direction(equation.space.lift(mixed - current.state))
                    offer = search.trial(mixed, float(search.score @ tangent))
            cached = _admit_trial_map(equation, current, offer, alpha, direction,
                                      allow_strict=conjugate)
            if cached is not None:
                trial = offer
                next_direction = offered_direction
            if trial is None:
                for _ in range(controls.max_backtracks):
                    trial = search.trial(current.state + scalar * direction, scalar * gain)
                    if trial is not None:
                        break
                    scalar *= controls.backtrack_factor
            if trial is None or np.array_equal(trial.state, current.state):
                break
            current = trial
            previous = next_direction
    except FloatingPointError:
        # Both current and the retained score seed belong to accepted work.
        # _trial_map restored any seed touched by the failing projection.
        pass
    finally:
        if frozen is not None:
            frozen.release()
    return None, current


def solve_ppml(
    equation: Equation, options: IolsOptions, controls: SolverOptions, initial, *,
    grouped_open: bool, certify, conjugate: bool = False,
) -> Point:
    """One canonical fixed-reference map per point, with one shared Phase 2 cap."""
    started = perf_counter()
    if initial is None:
        analytic = equation._cell_root(controls, options.eps)
        if analytic is not None:
            equation.pilot_seconds = perf_counter() - started
            return analytic

    remaining = options.max_phase2_evaluations
    # Try the existing grouped start, then the existing shifted-log pilot if
    # the grouped attempt cannot finish with its first reference.
    starts = (True, False) if initial is None and grouped_open else (False,)
    acceleration = {"conjugate": True} if conjugate else {}
    if conjugate and (frozen := _FrozenMetric.eligible(equation.space)) is not None:
        acceleration["frozen"] = frozen
    setup = started
    for grouped in starts:
        state = equation._group_seed() if grouped else (
            equation._shifted_start(options) if initial is None else initial
        )
        equation.space.effects._native_seeds.pop("score", None)
        current = _Iterate.at(equation, state)
        grid = equation._rho_grid(state, options, rows=current.evaluate(equation))
        equation.pilot_seconds += perf_counter() - setup
        limit = equation.evaluations + remaining
        for rho in (grid[:1] if grouped else grid):
            if equation.evaluations >= limit:
                break
            point, current = _attempt(
                equation, current, 1 / (1 + rho), options, controls, limit, certify,
                **acceleration,
            )
            if point is not None:
                return point
        remaining = limit - equation.evaluations
        if remaining == 0:
            break
        setup = perf_counter()
    raise ArithmeticError("absorbed PPML IOLS could not certify a fixed-reference solution")
