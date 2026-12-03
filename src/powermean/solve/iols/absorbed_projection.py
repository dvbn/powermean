"""Fit-local weighted projections for fixed-design absorbed IOLS."""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, lsmr

from powermean.data.collinearity_numeric import EPSILON
from powermean.errors import ConvergenceError
from powermean.fe.absorb_direct import PROBE_OPERATORS, REFUSALS
from powermean.fe.absorb_numeric import (
    Coefficients,
    PreparedWeights,
    checked_difference,
    checked_product,
    checked_sum,
)
from powermean.fe.groups import Grouping
from powermean.model.variance import FloatArray
from powermean.solve.iols.absorbed_cells import CellGraph
from powermean.solve.iols.absorbed_commuting import CommutingProjection
from powermean.solve.iols.absorbed_schur import (
    ConditionalProjection,
    DisconnectedProjection,
    SparseScoreProjection,
    factor_two_way,
)
from powermean.solve.linear_absorbed_numeric import direct_svd, full_rank
from powermean.solve.warm_joint_native import _NATIVE_ERRORS, NativeStep

_LSMR_TOL = 2e-15
_LSMR_LIMIT = 20000


class EffectSpace:
    """Project onto additive effects without expanding row indicators.

    For two blocks with few independent cycles, a cell-level potential is
    additive exactly when its signed sum on every cycle vanishes. Project
    cell means onto those linear constraints. Otherwise work directly with
    diagonally scaled grouping operators and their adjoints.
    """

    def __init__(
        self,
        groups: tuple[np.ndarray, ...],
        weight: FloatArray,
        *,
        allow_fast=True,
        factor_fe=False,
        cell_graph=None,
        fallbacks=None,
        native_projection=None,
        unit_totals=None,
        sparse_score=False,
    ):
        self.allow_fast = allow_fast
        self.factor_fe = factor_fe
        self.fallbacks = [] if fallbacks is None else fallbacks
        self.cell_graph = cell_graph
        self.native_projection = native_projection
        self.native_step = None
        self._native_seeds = {}
        self._sparse_score = None
        self.chol = None
        self.cycle_dual = None
        self.groups = groups
        self.weight = weight
        self.mass = (
            tuple(np.bincount(g, weight) for g in groups)
            if unit_totals is None else unit_totals
        )
        self.bounds = np.cumsum([0, *(len(t) for t in self.mass)])
        self.indicator_rank = len(self.mass[0]) if len(groups) == 1 else None
        self.cells = None
        self.schur = None
        self.conditional = None
        self.disconnected = None
        self.component_factors_requested = False
        self._component_fallback_slot = None
        if len(groups) == 2:
            if self.cell_graph is None:
                self.cell_graph = CellGraph.prepare(
                    *groups, *map(len, self.mass), factor_fe=factor_fe,
                    sparse_score=sparse_score,
                )
            graph = self.cell_graph
            self.indicator_rank = graph.rank
            if graph.cycle_edges is not None:
                assert graph.cells is not None
                mass = np.bincount(graph.cells, weight)
                if graph.cycle_edges:
                    self.cycle_dual = graph.normalized_dual(mass)
                if not graph.cycle_edges or self.cycle_dual is not None:
                    self.cells, self.cell_mass = graph.cells, mass
                else:
                    self.fallbacks.append(
                        "cell cycle weights outside range; using grouped LSMR"
                    )
            elif factor_fe:
                self._prepare_cell_factor()
        self.commuting = (
            CommutingProjection.prepare(groups, weight) if allow_fast else None
        )
        if factor_fe and len(groups) >= 3 and self.commuting is None:
            if self._factor_weights_valid():
                try:
                    self.conditional = ConditionalProjection.prepare(
                        groups, self.mass, weight, fallbacks=self.fallbacks
                    )
                except MemoryError:
                    self.fallbacks.append(
                        "conditional factor allocation failed; using grouped LSMR"
                    )
            else:
                self.fallbacks.append(
                    "inadmissible positive FE factor weights; using grouped LSMR"
                )
        if (
            not self.commuting
            and self.conditional is None
            and self.cells is None
            and self.schur is None
            and len(groups) > 1
        ):
            self.scale = 1 / np.sqrt(np.concatenate(self.mass))
            self.sqrt_w = np.sqrt(weight)
            self.operator = LinearOperator(
                (len(weight), self.bounds[-1]),
                self._multiply,
                self._transpose,
                dtype=np.float64,
            )
            if not factor_fe and native_projection is not None and (
                np.all(weight > 0)
                and np.isfinite(weight).all()
                and np.isfinite(self.scale).all()
                and np.all(self.scale > 0)
            ):
                self.native_step = NativeStep(native_projection, weight)

    def _factor_weights_valid(self) -> bool:
        return bool(
            self.weight.min() > 0
            and np.isfinite(self.weight.max())
            and all(np.all(np.isfinite(m) & (m > 0)) for m in self.mass)
        )

    def _prepare_cell_factor(self) -> None:
        graph = self.cell_graph
        if not self._factor_weights_valid():
            self.fallbacks.append(
                "inadmissible positive FE factor weights; using grouped LSMR"
            )
            return
        if graph.dense_cycles is not None:
            assert graph.cells is not None
            mass = np.bincount(graph.cells, self.weight)
            cycles = graph.dense_cycles
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                try:
                    dual = cycles / mass[:, None]
                    chol = linalg.cho_factor(cycles.T @ dual)
                except (FloatingPointError, linalg.LinAlgError, ValueError):
                    self.fallbacks.append(
                        "two-way cycle factor failed; using grouped LSMR"
                    )
                    return
            self.cells, self.cell_mass = graph.cells, mass
            self.cycles, self.dual, self.chol = cycles, dual, chol
            return
        free = graph.free_right
        if free is None:
            if graph.components is not None:
                self._component_fallback_slot = len(self.fallbacks)
            self.fallbacks.append(
                "two-way reduced factor over budget; using grouped LSMR"
            )
            return
        left, right = self.groups
        n0, n1 = map(len, self.mass)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                cross = np.bincount(
                    left * n1 + right, self.weight, minlength=n0 * n1
                ).reshape(n0, n1)
                normalized, factor = factor_two_way(cross, *self.mass, free)
                if factor is None:
                    raise linalg.LinAlgError("empty two-way Schur factor")
            except (FloatingPointError, linalg.LinAlgError, ValueError):
                # Subtraction can lose the positive mass of a weak connection.
                self.fallbacks.append("two-way Schur failed; using grouped LSMR")
                return
        self.cross, self.free, self.schur = normalized, free, factor

    def admit_component_factors(self):
        """Build numeric factors only on final fit or endpoint admission."""
        slot = self._component_fallback_slot
        if slot is None or self.component_factors_requested or self.commuting is not None:
            return
        self.component_factors_requested = True
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                self.disconnected = DisconnectedProjection(
                    self.cell_graph.components, self.mass, self.weight,
                )
        except (FloatingPointError, linalg.LinAlgError, ValueError, MemoryError):
            self.fallbacks[slot] = "two-way component factor failed; using grouped LSMR"
            return
        del self.fallbacks[slot]

    def _multiply(self, coefficients: FloatArray) -> FloatArray:
        levels = self.scale * coefficients
        result = levels[self.groups[0]]
        for start, stop, group in zip(
            self.bounds[1:-1], self.bounds[2:], self.groups[1:], strict=True
        ):
            result += levels[start:stop][group]
        result *= self.sqrt_w
        return result

    def _transpose(self, values: FloatArray) -> FloatArray:
        weighted = self.sqrt_w * values
        return self.scale * np.concatenate(
            [np.bincount(g, weighted) for g in self.groups]
        )

    def coordinates(self, values: FloatArray, *, role="other") -> FloatArray:
        """Fit within-block coordinates to a new working vector."""
        if len(self.groups) == 1:
            return np.bincount(self.groups[0], self.weight * values) / self.mass[0]
        if self.cells is not None:
            return np.bincount(self.cells, self.weight * values) / self.cell_mass
        if self.schur is not None:
            g, h = self.groups
            u = np.bincount(g, self.weight * values)
            v = np.bincount(h, self.weight * values)
            b = np.zeros_like(v)
            b[self.free] = linalg.cho_solve(
                self.schur, (v - self.cross.T @ u)[self.free]
            )
            return np.concatenate((u / self.mass[0] - self.cross @ b, b))
        if self.commuting is not None:
            return self.commuting.coordinates(self.groups, values)
        if self.conditional is not None:
            return self.conditional.coordinates(self.groups, self.weight * values)
        if self.disconnected is not None:
            weighted = self.weight * values
            margins = [
                np.bincount(group, weighted, minlength=len(mass))
                for group, mass in zip(self.groups, self.mass, strict=True)
            ]
            return self.disconnected.coordinates(*margins)
        return self._grouped_projection(values, role, lifted=False)

    def _native_projection(self, values, role):
        """Offer a checked raw projection in this metric's level gauge."""
        step = self.native_step
        step.calls.clear()
        solver = step.solver()
        if solver is None:
            return None
        # Only reuse raw projection coordinates of iterative maps. A slope or
        # terminal-check RHS has a different scale and supplies no useful seed.
        seed = self._native_seeds.get(role)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                found = self._native_candidate(values, step, solver, seed)
        except _NATIVE_ERRORS:
            return None
        if found is not None and role in {"pilot", "score"}:
            self._native_seeds[role] = found[0].copy()
        return found

    def _native_candidate(self, values, step, solver, seed):
        working = (
            values if seed is None else checked_difference(values, self.lift(seed))
        )
        blocks = step.projection.rhs(
            solver, working, tolerance=_LSMR_TOL, limit=_LSMR_LIMIT, calls=step.calls
        )
        if not step.calls[-1].converged[0]:
            return None
        coordinates = np.concatenate([block[:, 0] for block in blocks])
        if seed is not None:
            coordinates = checked_sum(seed, coordinates)
        return self._checked_projection(values, coordinates)

    def _checked_projection(self, values, coordinates, *, margins=None):
        index = self.lift(coordinates)
        residual = checked_difference(values, index, "FE projection residual")
        weighted = checked_product(self.weight, residual, "weighted FE residual")
        # Check every original level using the mass already computed for
        # this operator. Allow roundoff relative to the original RHS scale.
        peak = max(float(values.max()), -float(values.min()))
        bound = (64 * EPSILON) * peak
        valid = True
        for codes, mass in zip(self.groups, self.mass, strict=True):
            sums = np.bincount(codes, weighted)
            if margins is not None:
                margins.append(sums)
            if not np.all(np.abs(sums / mass) <= bound):
                if margins is None:
                    return None
                valid = False
        return (coordinates, index) if valid else None

    def refined_sparse_design(self, values):
        """Prefer the frozen factor for design, with the original grouped fallback."""
        try:
            direct = self._sparse_score.coordinates(values, self.groups, self.weight)
            found = self._refined_design_candidate(values, direct)
        except (*REFUSALS, RuntimeError):
            found = None
        if found is None:
            found = self._refined_design_candidate(values, self.coordinates(values))
        if found is None:
            raise FloatingPointError("frozen design failed its original level check")
        return found[1]

    def _refined_design_candidate(self, values, coordinates):
        margins = []
        found = self._checked_projection(values, coordinates, margins=margins)
        if found is None and all(np.isfinite(sums).all() for sums in margins):
            corrected = checked_sum(coordinates, self._sparse_score.correction(margins))
            found = self._checked_projection(values, corrected)
        return found

    def _offer_sparse_score(self):
        layout = self.cell_graph.sparse_score
        self.cell_graph.sparse_score = None
        if not self._factor_weights_valid():
            return
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                self._sparse_score = SparseScoreProjection.prepare(
                    layout, self.mass, self.weight
                )
        except REFUSALS:
            pass

    def _sparse_score_candidate(self, values):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                coordinates = self._sparse_score.coordinates(values, self.groups, self.weight)
                return self._checked_projection(values, coordinates)
        except (*REFUSALS, RuntimeError):
            return None

    def release_sparse_score(self):
        """Free the case factor and forfeit unused offers before final certification."""
        self._sparse_score = None
        if self.cell_graph is not None:
            self.cell_graph.sparse_score = None

    def _grouped_projection(self, values, role, *, lifted):
        if self._sparse_score is not None and role in ("score", "frozen metric"):
            found = self._sparse_score_candidate(values)
            if found is not None:
                return found[1] if lifted else found[0]
            if role == "frozen metric":
                raise FloatingPointError("frozen score failed its original level check")
            self.release_sparse_score()
        if self.native_step is not None:
            found = self._native_projection(values, role)
            if found is not None:
                return found[1] if lifted else found[0]
            self._native_seeds.pop(role, None)
        solution = lsmr(
            self.operator,
            self.sqrt_w * values,
            atol=_LSMR_TOL,
            btol=_LSMR_TOL,
            conlim=0,
            maxiter=_LSMR_LIMIT,
        )
        if solution[1] == 7:
            raise ArithmeticError(
                "weighted fixed-effect projection reached its iteration limit"
            )
        if (
            role == "score" and self.cell_graph is not None
            and self.cell_graph.sparse_score is not None
            # Count LSMR bidiagonal iterations for this completed RHS.
            and solution[2] >= PROBE_OPERATORS
        ):
            self._offer_sparse_score()
        coordinates = solution[0] * self.scale
        return self.lift(coordinates) if lifted else coordinates

    def additive_cells(self, coordinates: FloatArray) -> FloatArray:
        """Remove the cycle contrasts annihilated by the fitted-index lift."""
        if self.cycle_dual is not None:
            edges, signs, owners = self.cell_graph.cycle_edges
            values = coordinates[edges]
            peak = np.max(np.abs(values))
            scale = np.ldexp(1.0, np.frexp(peak)[1] - 1) if peak > 1e280 else 1.0
            contrasts = np.bincount(owners, signs * (values / scale))
            result = coordinates.copy()
            with np.errstate(over="raise", invalid="raise"):
                result[edges] = (
                    values / scale - self.cycle_dual * contrasts[owners]
                ) * scale
            return result
        if self.chol is None:
            return coordinates
        return coordinates - self.dual @ linalg.cho_solve(
            self.chol, self.cycles.T @ coordinates
        )

    def lift(self, coordinates: FloatArray) -> FloatArray:
        """Build an additive row index from FE coordinates."""
        if self.cells is not None:
            return self.additive_cells(coordinates)[self.cells]
        result = coordinates[self.groups[0]]
        for start, stop, group in zip(
            self.bounds[1:-1], self.bounds[2:], self.groups[1:], strict=True
        ):
            result += coordinates[start:stop][group]
        return result

    def project(self, values: FloatArray) -> FloatArray:
        """Project row values into the additive FE space."""
        if self.native_step is not None:
            return self._grouped_projection(values, "effect projection", lifted=True)
        return self.lift(self.coordinates(values))


class RankFactor:
    """One private joint fit's unit-weight factor offer on its final rank rows."""

    def __init__(self, *, sparse_score=False) -> None:
        self.sparse_score = sparse_score
        self.grouping: Grouping | None = None
        self.effects: EffectSpace | None = None
        self.accepted = False

    def project(self, prepared: PreparedWeights, values: FloatArray) -> Coefficients | None:
        """Project the rank coordinator's checked unit-weight regressors."""
        self.grouping = prepared.grouping
        groups = tuple(block.codes for block in self.grouping.blocks)
        self.effects = EffectSpace(
            groups, prepared.weights, factor_fe=True, unit_totals=prepared.totals,
            sparse_score=self.sparse_score,
        )
        factor = self.effects.conditional
        if factor is None:
            return None
        blocks = tuple(np.empty((len(mass), values.shape[1])) for mass in self.effects.mass)
        with np.errstate(all="raise"):
            for j in range(values.shape[1]):
                coords = factor.coordinates(groups, values[:, j], rank_gauge=True)
                for block, start, stop in zip(
                    blocks, self.effects.bounds[:-1], self.effects.bounds[1:], strict=True
                ):
                    block[:, j] = coords[start:stop]
        return blocks

    def accept(self) -> None:
        self.accepted = True


def _check_weighted_linear_rank(within: FloatArray, r: FloatArray) -> None:
    """Admit well-separated full rank from QR, or read the original weighted SVD."""
    columns = within.shape[1]
    spectrum, _ = direct_svd(r)
    if spectrum.outcome == "ok" and r.shape[0] == columns:
        largest = float(spectrum.values[0])
        if largest >= np.finfo(float).tiny:
            ratio = float(spectrum.values[-1]) / largest
            # Trust the reduced factor only when even the squared relative
            # singular value clears the original design's relative cutoff.
            # All other decisions, including every refusal, use the frozen SVD.
            if ratio * ratio > EPSILON * max(within.shape):
                return
    attempt, message = direct_svd(within)
    if attempt.rank is None:
        status, reason = "factorization", f"direct_svd: {message}"
    elif not full_rank(attempt, columns):
        status = "rank_deficient"
        reason = (
            f"numerical rank {attempt.rank} of {columns} at the cutoff "
            f"{attempt.cutoff:.3e}"
        )
    else:
        return
    raise ConvergenceError(
        "convergence.not_converged",
        {"reason": reason},
        status=status,
        last_state=attempt,
    )


class ModelSpace:
    """Weighted within slopes and FE lifts, prepared once per weight vector."""

    def __init__(
        self,
        x: FloatArray,
        effects: EffectSpace,
        *,
        rank_within=None,
        checked_rank=False,
        normalized=None,
        weighted_linear=False,
        design_projection=None,
    ):
        self.x, self.effects = x, effects
        sqrt_w = np.sqrt(effects.weight)
        self.k = x.shape[1]
        if weighted_linear:
            # Keep the admitted power-of-two design units for both rank and fit.
            self.design, self.sd = x, np.ones(self.k)
        elif normalized is None:
            centered = x - x[0]
            self.sd = np.std(centered, axis=0)
            if np.any(self.sd == 0) or not np.isfinite(self.sd).all():
                raise ArithmeticError("invalid scale for an active slope")
            centered /= self.sd
            self.design = centered
        else:
            self.design, self.sd = normalized
        within = np.empty_like(self.design, order="F")
        self.rank_offers = (
            0 if rank_within is None else sum(c is not None for c in rank_within)
        )
        self.rank_reused = 0
        project_design = effects.project if design_projection is None else design_projection
        for j in range(self.k):
            cached = None if rank_within is None else rank_within[j]
            if cached is not None and checked_rank:
                residual, scale, _ = cached
                try:
                    with np.errstate(all="raise"):
                        np.multiply(residual, scale / self.sd[j], out=within[:, j])
                except FloatingPointError:
                    pass
                else:
                    self.rank_reused += 1
                    continue
            elif cached is not None and effects.commuting is not None:
                residual, scale, error = cached
                multiplier = scale / self.sd[j]
                # The seven commuting terms bound the entire FE remainder.
                if 7 * error * abs(multiplier) <= 64 * np.finfo(float).eps:
                    np.multiply(residual, multiplier, out=within[:, j])
                    self.rank_reused += 1
                    continue
            np.subtract(
                self.design[:, j], project_design(self.design[:, j]), out=within[:, j]
            )
        if self.k:
            if weighted_linear:
                with np.errstate(over="raise", under="raise", invalid="raise"):
                    within *= sqrt_w[:, None]
                # Keep W available until its near-boundary rank has been decided.
                q, r = linalg.qr(within, mode="economic", check_finite=True)
                _check_weighted_linear_rank(within, r)
            else:
                within *= sqrt_w[:, None]
                q, r = linalg.qr(
                    within, mode="economic", overwrite_a=True, check_finite=False
                )
            del within
            if r.shape != (self.k, self.k) or np.any(np.diag(r) == 0):
                raise ArithmeticError("unidentified within slope")
            self.r = r
            self.slope_map = linalg.solve_triangular(
                r, q.T, overwrite_b=True, check_finite=False
            )
            self.slope_map *= sqrt_w
        else:
            self.slope_map = np.empty((0, len(x)))

    def project(self, values: FloatArray, *, role="other") -> FloatArray:
        """Return slopes followed by the coordinates of their summed fixed effects."""
        beta = self.slope_map @ values
        levels = self.effects.coordinates(values - self.design @ beta, role=role)
        return np.concatenate((beta, levels))

    def lift(self, state: FloatArray) -> FloatArray:
        """Build a row index from scaled slopes and fixed effects."""
        return self.design @ state[: self.k] + self.effects.lift(state[self.k :])
