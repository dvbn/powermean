"""One basis-free Newton index of a fixed-effect least-squares endpoint.

The within columns and their FE coefficients belong to the completed solve.
Only a small slope solve and a normalized grouped FE RHS remain. Accurate
same-row forces avoid solving inconsistent rounded redundant FE equations.
No fitted coefficients or index are updated, and no second fit is performed.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, cg

from powermean.fe.absorb_numeric import group_sums
from powermean.fe.groups import Grouping
from powermean.model.variance import FloatArray
from powermean.solve.convergence import EquationCheck
from powermean.solve.newton_check import ACTION_RTOL, failed, index_check
from powermean.systems.joint import _weighted_moment


@dataclass(frozen=True, eq=False)
class LinearNewtonCheck:
    """The final scalar and a same-metric small factor for requested inference."""

    equation: EquationCheck
    gram: FloatArray | None = None
    factor: tuple | None = None
    iterations: int = 0


class _Groups:
    """One invariant level ordering for accurate score and action reductions."""

    def __init__(
        self, grouping: Grouping, weights: FloatArray,
        masses: tuple[FloatArray, ...] | None = None,
    ) -> None:
        self.grouping = grouping
        self.weights = weights
        self.mass = masses if masses is not None else tuple(
            group_sums(weights, block.codes, block.n_levels)
            for block in grouping.blocks
        )
        self.root = tuple(np.sqrt(value) for value in self.mass)
        self.orders = tuple(np.argsort(block.codes, kind="stable") for block in grouping.blocks)
        self.cuts = tuple(np.cumsum(block.counts) for block in grouping.blocks)
        self.sizes = tuple(block.n_levels for block in grouping.blocks)
        self.offsets = np.cumsum((0, *self.sizes))

    def accurate(self, values: FloatArray) -> tuple[FloatArray, ...]:
        """Faithfully sum identical stored row values, including severe cancellation."""
        found = []
        for order, cuts in zip(self.orders, self.cuts, strict=True):
            sorted_values = values[order]
            sums = np.empty(len(cuts))
            start = 0
            for j, stop in enumerate(cuts):
                sums[j] = math.fsum(sorted_values[start:stop])
                start = int(stop)
            found.append(sums)
        return tuple(found)

    def lift(self, values: FloatArray) -> FloatArray:
        """Original-order FE index from packed level coefficients."""
        found = np.zeros(self.weights.size)
        for j, block in enumerate(self.grouping.blocks):
            found += values[self.offsets[j]:self.offsets[j + 1]][block.codes]
        return found

    def nuisance(self, right: tuple[FloatArray, ...], limit: int) -> tuple[FloatArray, int]:
        """Resolve the small normal RHS, never use an absolute cold-zero floor."""
        if len(right) == 1:
            return (right[0] / self.mass[0])[self.grouping.blocks[0].codes], 0
        root = np.concatenate(self.root)
        scaled = np.concatenate(right) / root
        maximum = float(np.max(np.abs(scaled), initial=0.0))
        if maximum == 0:
            return np.zeros(self.weights.size), 0
        _, exponent = math.frexp(maximum)
        normalized = np.ldexp(scaled, -exponent)

        def multiply(value: FloatArray) -> FloatArray:
            h = self.lift(value / root)
            weighted = self.weights * h
            return np.concatenate(tuple(
                group_sums(weighted, b.codes, b.n_levels)
                for b in self.grouping.blocks
            )) / root

        iterations = 0
        def counted(_value: FloatArray) -> None:
            nonlocal iterations
            iterations += 1

        size = scaled.size
        coefficients, status = cg(
            LinearOperator((size, size), matvec=multiply, dtype=np.float64),
            normalized, rtol=1e-12, maxiter=min(150, limit), callback=counted,
        )
        if status != 0 or not np.isfinite(coefficients).all():
            raise FloatingPointError(f"the normalized FE Newton RHS is unresolved (CG {status})")
        h = np.ldexp(self.lift(coefficients / root), exponent)
        achieved = self.accurate(self.weights * h)
        residual = np.concatenate(tuple(
            (left - target) / scale for left, target, scale in zip(
                achieved, right, self.root, strict=True
            )
        ))
        if float(np.max(np.abs(residual), initial=0.0)) / maximum > ACTION_RTOL:
            raise FloatingPointError("the normalized FE Newton action misses its original equations")
        return h, iterations


def check(
    design: FloatArray,
    within: FloatArray,
    column_effects: tuple[FloatArray, ...],
    grouping: Grouping,
    weights: FloatArray,
    weighted_residual: FloatArray,
    tolerance: float,
    *,
    max_sweeps: int,
    frequency: bool = False,
    column_norms: FloatArray | None = None,
    level_totals: tuple[FloatArray, ...] | None = None,
) -> LinearNewtonCheck:
    """FWL proposal in the original span, verified before any inference skip."""
    try:
        groups = _Groups(grouping, weights, level_totals)
        level_force = groups.accurate(weighted_residual)
        raw_force = _weighted_moment(
            design, np.ones(weights.shape), weighted_residual, compensated=True
        )
        scale = np.ones(design.shape[1]) if column_norms is None else column_norms
        slope_force = raw_force / scale
        for effects, force in zip(column_effects, level_force, strict=True):
            slope_force -= effects.T @ force
        factor, gram = None, None
        beta = np.zeros(design.shape[1])
        if beta.size:
            gram = within.T @ (weights[:, None] * within)
            with warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                factor = lu_factor(gram, check_finite=False)
            beta = lu_solve(factor, slope_force, check_finite=False)
        # Reconstruct in the original column span. Entrywise normalization of
        # light columns need not be reversible, so W@beta is only a proposal.
        change = design @ (beta / scale)
        for block, effects in zip(grouping.blocks, column_effects, strict=True):
            change -= (effects @ beta)[block.codes]
        used = groups.accurate(weights * change)
        right = tuple(a - b for a, b in zip(level_force, used, strict=True))
        nuisance, iterations = groups.nuisance(right, max_sweeps)
        change += nuisance
        if not np.isfinite(change).all():
            raise FloatingPointError("the linear Newton index is not representable")
        actual_levels = groups.accurate(weights * change)
        actual_slopes = _weighted_moment(
            design, np.ones(weights.shape), weights * change, compensated=True
        )
        force = np.concatenate((raw_force / scale, *(
            x / mass for x, mass in zip(level_force, groups.root, strict=True)
        )))
        actual = np.concatenate((actual_slopes / scale, *(
            x / mass for x, mass in zip(actual_levels, groups.root, strict=True)
        )))
        peak = max(float(np.max(np.abs(force), initial=0.0)),
                   float(np.max(np.abs(actual), initial=0.0)))
        error = float(np.max(np.abs(actual - force), initial=0.0))
        if (error != 0 if peak == 0 else error / peak > ACTION_RTOL):
            raise FloatingPointError("the full linear Newton action is unresolved")
        multiplicity = weights if frequency else np.ones(weights.shape)
        return LinearNewtonCheck(index_check(change, multiplicity, tolerance), gram, factor, iterations)
    except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError, LinAlgWarning) as error:
        return LinearNewtonCheck(failed(tolerance, f"original Newton action unavailable: {error}"))
