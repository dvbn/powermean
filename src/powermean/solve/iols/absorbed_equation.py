"""The shifted-log pilot and exact fixed-design map of the joint FE candidate."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import linalg

from powermean.fe.profile_arithmetic import level_log_sums
from powermean.model.rows import RowEvaluation, evaluate_criterion, evaluate_rows
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance, score_unit
from powermean.solve.group_mean_start import _mean_step
from powermean.solve.iols.absorbed_projection import ModelSpace
from powermean.solve.iols.kernel_grid import (
    _adapt_anderson_m,
    _criterion_stagnated,
    _direct_step_rho_grid,
    _windowed_contraction_rate,
)
from powermean.solve.iols.options import IolsOptions
from powermean.solve.options import SolverOptions

Family = PowerVariance | NB2Variance


def maximum(values: FloatArray) -> float:
    """Largest absolute coordinate, including the empty slope vector."""
    return float(np.max(np.abs(values), initial=0.0))


def _anderson_proposal(plain, delta, previous, residuals, depth, *, ready):
    """Mix bounded history of accepted fixed-point iterates in model coordinates."""
    previous.append(plain)
    residuals.append(delta)
    if len(previous) > depth + 1:
        previous.pop(0)
        residuals.pop(0)
    if len(previous) < 2 or not ready:
        return None
    differences = np.column_stack([delta - d for d in residuals[:-1]])
    gamma = linalg.lstsq(differences, delta, check_finite=False)[0]
    trial = plain.copy()
    for g, old in zip(gamma, previous[:-1], strict=True):
        trial += g * (old - plain)
    return trial if np.isfinite(trial).all() else None


@dataclass
class Point:
    """Joint point re-evaluated on the original estimating equations."""

    state: FloatArray
    index: FloatArray
    rows: RowEvaluation
    slope_score: float
    level_score: float
    feasibility: float


class Equation:
    """All fixed projections use the original case weights.

    For a power variance, profile each first-block intercept in closed form.
    At fixed remaining index t, its exponential equals
    sum(a*z*exp((1-tau)*t))/sum(a*exp((2-tau)*t)).
    Positive NB2 uses the full additive state.
    """

    def __init__(
        self,
        space: ModelSpace,
        z: FloatArray,
        offset: FloatArray,
        variance: Family,
        *,
        profile: bool = True,
        quotient: bool = False,
    ):
        self.space, self.z, self.offset, self.variance = space, z, offset, variance
        self.weight = space.effects.weight
        self.unit = score_unit(z, self.weight, variance)
        block = (
            int(np.argmax([len(m) for m in space.effects.mass]))
            if quotient and len(space.effects.groups) >= 3
            else 0
        )
        self.group = space.effects.groups[block]
        self.mass = space.effects.mass[block]
        self.quotient = quotient
        self.profile_block = block
        self.profile_start = space.k + space.effects.bounds[block]
        self.tau = (
            variance.tau
            if isinstance(variance, PowerVariance)
            else (1.0 if variance.kappa == 0 else None)
        )
        self.profile = profile and self.tau is not None
        with np.errstate(divide="ignore"):
            self.logz = np.log(z)
        self.logw = np.log(self.weight)
        self.log_wz = self.logw + self.logz
        self.fixed_numerator = (
            self._log_group_sum(self.log_wz) if self.profile and self.tau == 1 else None
        )
        self.fixed_denominator = (
            np.log(self.mass) if self.profile and self.tau == 2 else None
        )
        self.ppml_total = None
        if (
            self.quotient
            and self.fixed_numerator is not None
            and maximum(self.fixed_numerator) < 100
            and maximum(self.logw) < 100
        ):
            self.ppml_total = np.bincount(self.group, self.weight * self.z)
        self.evaluations = 0
        self.pilot_seconds = 0.0

    def centered(self, state: FloatArray) -> FloatArray:
        """Remove the first block whose score is solved analytically."""
        effects = self.space.effects
        if self.quotient and effects.cells is not None:
            state[self.space.k :] = effects.additive_cells(state[self.space.k :])
        if self.profile and effects.cells is None:
            state[self.profile_start : self.profile_start + len(self.mass)] = 0
        return state

    def _log_group_sum(self, terms: FloatArray) -> FloatArray:
        peak_all = np.max(terms)
        if np.isnan(peak_all) or np.isposinf(peak_all):
            raise FloatingPointError("nonfinite IOLS trial in the profile sum")
        sums = np.bincount(self.group, np.exp(terms - peak_all))
        if np.all(sums > np.sqrt(np.finfo(float).tiny)):
            return peak_all + np.log(sums)
        peak = np.full(len(self.mass), -np.inf)
        np.maximum.at(peak, self.group, terms)
        if not np.isfinite(peak).all():
            raise ArithmeticError("a profiled FE level has no positive finite mass")
        total = np.bincount(self.group, np.exp(terms - peak[self.group]))
        return peak + np.log(total)

    def index(self, state: FloatArray) -> FloatArray:
        """Lift the joint state and apply the exact block profile when active."""
        return self.profile_index(self.offset + self.space.lift(state))

    def profile_index(self, base: FloatArray) -> FloatArray:
        """Profile a caller-owned row index in place."""
        if self.profile:
            num = self.fixed_numerator
            if num is None:
                num = self._log_group_sum(self.log_wz + (1 - self.tau) * base)
            den = self.fixed_denominator
            if den is None:
                den = self._log_group_sum(self.logw + (2 - self.tau) * base)
            base += (num - den)[self.group]
        return base

    def _ppml_change(self, state, param, *, base=None):
        """Ordinary-range profiled PPML, one row exponential for both uses."""
        if self.ppml_total is None:
            return None
        if base is None:
            base = self.space.lift(state)
            base += self.offset
        else:
            base = base.copy()
        if not (np.min(base) >= -100 and np.max(base) <= 100):
            return None
        np.exp(base, out=base)
        denominator = np.bincount(self.group, self.weight * base)
        base *= (self.ppml_total / denominator)[self.group]
        np.subtract(self.z, base, out=base)
        base *= param
        return base

    def step(self, state: FloatArray, param: float, pilot: bool, *,
             base=None, index=None) -> FloatArray:
        """Project a shifted-log pilot or exact score increment."""
        self.evaluations += 1
        change = None if pilot else self._ppml_change(state, param, base=base)
        if change is None:
            change = self._log_change(state, param, pilot, index=index)
        if self.quotient and self.profile and len(self.space.effects.groups) >= 3:
            change -= (np.bincount(self.group, self.weight * change) / self.mass)[
                self.group
            ]
        return self.centered(
            self.space.project(change, role="pilot" if pilot else "score")
        )

    def _log_change(self, state, param, pilot, *, index=None):
        q = self.index(state) if index is None else index
        with np.errstate(
            over="ignore", invalid="ignore", under="ignore", divide="ignore"
        ):
            if self.tau is None:
                log_weight = q - np.logaddexp(0.0, np.log(self.variance.kappa) + q)
            else:
                log_weight = (2 - self.tau) * q
            log_pos = self.logz - q + log_weight
            if pilot:
                log_delta = np.log(param)
                change = np.logaddexp(log_pos, log_delta) - np.logaddexp(
                    log_weight, log_delta
                )
            else:
                # Form the difference near the root without subtracting two large terms.
                gap = self.logz - q
                mag = np.maximum(log_pos, log_weight) + np.log(param)
                change = np.sign(gap) * np.exp(mag + np.log(-np.expm1(-np.abs(gap))))
        if not np.isfinite(change).all():
            raise FloatingPointError("IOLS working response is not finite")
        return change

    def moments(self, rows: RowEvaluation) -> tuple[float, float]:
        """Return the scaled original slope and fixed-effect moments."""
        weighted = self.weight * rows.score / self.unit
        total = self.weight.sum()
        slope = maximum(self.space.x.T @ (weighted / total))
        if isinstance(self.variance, PowerVariance) and not 1 <= self.variance.tau <= 2:
            slope = max(slope, maximum(self.space.x.T @ weighted))
        level = 0.0
        for group, mass in zip(
            self.space.effects.groups, self.space.effects.mass, strict=True
        ):
            sums = np.bincount(group, weighted)
            slope = max(slope, maximum(sums / total))
            if (
                isinstance(self.variance, PowerVariance)
                and not 1 <= self.variance.tau <= 2
            ):
                slope = max(slope, maximum(sums))
            level = max(level, maximum(sums / mass))
        return slope, level

    def assess(self, state: FloatArray, controls: SolverOptions, eps: float, *,
               index=None, rows=None) -> Point:
        """Check fresh slope scores, FE level scores, and summed-index feasibility."""
        q = self.index(state) if index is None else index
        if rows is None:
            rows = evaluate_rows(self.z, q, variance=self.variance)
        slope, level = self.moments(rows)
        fe = q - self.offset - self.space.x @ (state[: self.space.k] / self.space.sd)
        feasibility = maximum(fe - self.space.effects.project(fe))
        if not (
            slope <= controls.gradient_tol
            and level <= controls.tol
            and feasibility <= 10 * eps
        ):
            raise ArithmeticError(
                f"terminal checks failed: score={slope:g}, "
                f"level={level:g}, FE space={feasibility:g}"
            )
        return Point(state, q, rows, slope, level, feasibility)

    def _attempt(self, initial, param, pilot, options, limit):
        state = initial.copy()
        eps = max(options.eps * 10, 1e-5) if pilot else options.eps
        depth = options.anderson_m
        previous, residuals, norms = [], [], []
        budget = (
            min(options.max_phase1_iterations, options.stopcrit)
            if pilot
            else options.stopcrit
        )
        cached_step = None
        for _ in range(budget):
            if self.evaluations >= limit:
                break
            if cached_step is None:
                delta = self.step(state, param, pilot)
            else:
                delta = cached_step
                self.evaluations += (
                    1  # Preserve the source loop's logical evaluation allowance.
                )
                cached_step = None
            norm = maximum(delta)
            if norm <= eps:
                trial = state + delta
                if (
                    self.evaluations < limit
                    and maximum(self.step(trial, param, pilot)) <= 10 * eps
                ):
                    return trial
            norms.append(norm)
            if not np.isfinite(norm) or _criterion_stagnated(norms, eps=eps):
                break
            plain = state + delta
            if depth:
                if len(norms) % 10 == 0:
                    depth = _adapt_anderson_m(depth, _windowed_contraction_rate(norms))
                trial = _anderson_proposal(
                    plain,
                    delta,
                    previous,
                    residuals,
                    depth,
                    ready=len(norms) > options.anderson_m + 1,
                )
                if trial is not None and self.evaluations < limit:
                    try:
                        test = self.step(trial, param, pilot)
                    except FloatingPointError:
                        test = None
                    if test is not None and linalg.norm(test) < 1.1 * linalg.norm(
                        delta
                    ):
                        plain = trial
                        cached_step = test
            state = plain
        return None

    def _exterior_attempt(self, state, alpha, options, controls, limit):
        """Use the projected score with the frozen criterion Armijo safeguard.

        Anderson can converge to a repelling stationary point. In this domain use
        the plain map with descent, charging fresh trials to phase two.
        """

        def evaluate(index):
            self.evaluations += 1
            rows = evaluate_rows(self.z, index, variance=self.variance)
            loss = self.weight @ evaluate_criterion(
                self.z, index, variance=self.variance
            )
            score = self.weight * rows.score
            # Original additive FE and slope moments for the roundoff tie-break.
            norm = np.abs(self.space.x.T @ score).sum()
            norm += sum(
                np.abs(np.bincount(g, score)).sum() for g in self.space.effects.groups
            )
            return rows.score, loss, norm

        def acceptable(change, decrement, loss, old_norm, new_norm):
            return change <= -controls.armijo * decrement or (
                abs(change) <= 16 * np.finfo(float).eps * abs(loss)
                and new_norm < old_norm
            )

        q = self.index(state)
        score, loss, norm = evaluate(q)
        for _ in range(options.stopcrit):
            delta = self.space.project(alpha * score, role="score")
            if maximum(delta) <= options.eps:
                try:
                    return self.assess(state, controls, options.eps)
                except ArithmeticError:
                    if not np.any(delta):
                        return None
            direction = self.space.lift(delta)
            decrement = (self.weight * score) @ direction
            if not np.isfinite(decrement) or decrement <= 0:
                return None
            scale = 1.0
            for _ in range(controls.max_backtracks):
                if self.evaluations >= limit:
                    return None
                trial = state + scale * delta
                try:
                    score_t, loss_t, norm_t = evaluate(self.index(trial))
                except FloatingPointError:
                    scale *= controls.backtrack_factor
                    continue
                change = loss_t - loss
                if acceptable(change, scale * decrement, loss, norm, norm_t):
                    score, loss, norm, state = score_t, loss_t, norm_t, trial
                    break
                scale *= controls.backtrack_factor
            else:
                return None
        return None

    def _cell_root(self, controls, eps):
        """Check the analytic occupied-cell means against the joint model."""
        space = self.space
        cells = self.group if len(space.effects.groups) == 1 else space.effects.cells
        if cells is None:
            return None
        mass = np.bincount(cells, self.weight)
        means = np.bincount(cells, self.weight * self.z) / mass
        if not np.all(means > 0):
            return None
        target = np.log(means[cells]) - self.offset
        proposal = space.project(target)
        if maximum(space.lift(proposal) - target) > eps:
            return None
        try:
            return self.assess(self.centered(proposal), controls, eps)
        except ArithmeticError:
            # Within-cell slopes can still have a nonzero score.
            return None

    def _commuting_curvature(self, h):
        """Upper bound in the quotient by the profiled block.

        Commutation splits its orthogonal complement into mutually orthogonal
        components in the remaining FE spaces and the within-slope space.
        The triangle inequality in the h-metric bounds the squared norm by
        the sum of their individual curvature bounds times the original norm.
        Minimizing over the profiled block can only reduce that numerator.
        """
        space = self.space
        bound = sum(
            np.max(np.bincount(g, h) / counts)
            for i, (g, counts) in enumerate(
                zip(space.effects.groups, space.effects.commuting.counts, strict=True)
            )
            if i != self.profile_block
        )
        if space.k:
            qt = (space.r @ space.slope_map) / np.sqrt(self.weight[0])
            bound += np.linalg.eigvalsh((qt * h) @ qt.T)[-1]
        return bound * (1 + 64 * np.finfo(float).eps)

    def _rho_grid(self, state, options, *, rows=None):
        space = self.space
        if rows is None:
            rows = evaluate_rows(self.z, self.index(state), variance=self.variance)
        # The row maximum bounds the generalized curvature Rayleigh quotient
        # in the fixed weighted model space, including after block profiling.
        curvature = np.max(rows.observed_curvature)
        if (
            self.profile
            and len(space.effects.groups) == 1
            and space.k
            and np.all(rows.observed_curvature >= 0)
        ):
            # The source curvature pilot, now with one intercept per level.
            h = rows.observed_curvature * self.weight
            mass = np.bincount(self.group, h)
            if np.all(mass > 0):
                within = space.design.copy()
                for j in range(space.k):
                    within[:, j] -= (np.bincount(self.group, h * within[:, j]) / mass)[
                        self.group
                    ]
                relative = linalg.solve_triangular(
                    space.r.T, (np.sqrt(h)[:, None] * within).T, lower=True
                )
                curvature = np.linalg.eigvalsh(relative @ relative.T)[-1]
        if (
            self.quotient
            and self.profile
            and space.effects.commuting is not None
            and np.all(rows.observed_curvature >= 0)
        ):
            curvature = min(
                curvature, self._commuting_curvature(rows.observed_curvature)
            )
        alpha = 1 / max(1 + np.exp(options.rho_log_min), curvature)
        return _direct_step_rho_grid(alpha, 1 / (1 + np.exp(options.rho_log_max)))[0]

    def _group_seed(self):
        """One prepared_group_mean_state sweep, reusing the fit's logs and groups."""
        effects = self.space.effects
        base = self.offset.copy()
        levels = []
        for i, (codes, mass) in enumerate(
            zip(effects.groups, effects.mass, strict=True)
        ):
            if self.profile and i == self.profile_block:
                level = np.zeros(len(mass))
            elif self.tau is None or self.tau == 1:
                level = _mean_step(self.log_wz, self.logw, base, codes, len(mass))
            else:
                num = level_log_sums(
                    self.log_wz + (1 - self.tau) * base, codes, len(mass)
                )
                den = level_log_sums(
                    self.logw + (2 - self.tau) * base, codes, len(mass)
                )
                level = num - den
            levels.append(level)
            base += level[codes]
        coordinates = (
            effects.coordinates(base - self.offset)
            if effects.cells is not None
            else np.concatenate(levels)
        )
        return np.concatenate((np.zeros(self.space.k), coordinates))

    def _direct_open(self, options, controls):
        """One bounded exact-map attempt before the original shifted-log pilot."""
        state = self._group_seed()
        rho = self._rho_grid(state, options)[0]
        t = perf_counter()
        limit = self.evaluations + min(512, options.max_phase2_evaluations // 4)
        trial = self._attempt(state, 1 / (1 + rho), False, options, limit)
        point = None if trial is None else self.assess(trial, controls, options.eps)
        return point, perf_counter() - t

    def _shifted_start(self, options):
        space = self.space
        state = self.centered(space.project(np.log1p(self.z) - self.offset))
        for shift in options.delta_grid:
            try:
                trial = self._attempt(state, shift, True, options, np.inf)
            except FloatingPointError:
                trial = None
            if trial is not None:
                state = trial
        return state

    def solve(
        self,
        options: IolsOptions,
        controls: SolverOptions,
        start=None,
        *,
        grouped_open=False,
        admit_opening=None,
    ):
        """Solve one joint member on the prepared projection space."""
        before = perf_counter()
        opening_used = 0
        opening_seconds = 0.0
        if start is None:
            point = self._cell_root(controls, options.eps)
            if point is not None:
                self.pilot_seconds = perf_counter() - before
                return point
            if grouped_open:
                mark = self.evaluations
                t = perf_counter()
                try:
                    point, opening_seconds = self._direct_open(options, controls)
                except ArithmeticError:
                    point, opening_seconds = None, perf_counter() - t
                opening_used = self.evaluations - mark
                setup_seconds = perf_counter() - before - opening_seconds
                testing = perf_counter()
                if point is not None and (
                    admit_opening is None or admit_opening(point)
                ):
                    self.pilot_seconds = setup_seconds
                    return point
                before += perf_counter() - testing
            state = self._shifted_start(options)
        else:
            state = start
        grid = self._rho_grid(state, options)
        limit = self.evaluations + options.max_phase2_evaluations - opening_used
        self.pilot_seconds = perf_counter() - before - opening_seconds
        for rho in grid:
            if self.evaluations >= limit:
                break
            if self.tau is not None and not 1 <= self.tau <= 2:
                point = self._exterior_attempt(
                    state, 1 / (1 + rho), options, controls, limit
                )
                if point is not None:
                    return point
                continue
            try:
                trial = self._attempt(state, 1 / (1 + rho), False, options, limit)
            except FloatingPointError:
                continue
            if trial is not None:
                return self.assess(trial, controls, options.eps)
        raise ArithmeticError(
            "absorbed IOLS exhausted its step grid or evaluation budget"
        )
