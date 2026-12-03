"""One positive joint metric, shared by checked actions and root preconditioning.

The admitted fit owns NativeProjection. A weighted point owns one NativeStep,
one projected slope matrix and one small Gram factor. Repeated right-hand sides
reuse that state. The callers retain their distinct original-equation checks:
native success alone is not a direction or statistical certificate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, cast

import numpy as np

from powermean.fe import reductions as _reductions
from powermean.fe.absorb_numeric import (
    PreparedWeights,
    _checked,
    checked_difference,
    checked_product,
    checked_quotient,
    checked_sum,
    forward_order,
    symmetric_order,
)
from powermean.fe.certificate_basis import CertificateBasis, embed, lift
from powermean.fe.certificate_coordinates import coordinates
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_geometry import moment
from powermean.solve.joint_coordinates import CoordinateMap
from powermean.solve.warm_joint_native import (
    NativeBatch,
    NativeProjection,
    NativeStep,
)

_ERRORS = (ArithmeticError, RuntimeError, ValueError, TypeError, MemoryError)
_EPS = float(np.finfo(np.float64).eps)
_NATIVE_COORDINATES = CoordinateMap.native_offer
_NATIVE_COORDINATES_CODE = _NATIVE_COORDINATES.__code__


class _Triangular(Protocol):
    def __call__(
        self, a: FloatArray, b: FloatArray, /, *, lower: bool, check_finite: bool
    ) -> FloatArray: ...


_triangular = cast("_Triangular", import_module("scipy.linalg").solve_triangular)


class _CG(Protocol):
    def __call__(
        self,
        operator: object,
        b: FloatArray,
        /,
        *,
        M: object,  # noqa: N803 - SciPy's keyword name.
        rtol: float,
        maxiter: int,
        callback: Callable[[FloatArray], None],
    ) -> tuple[FloatArray, int]: ...


_iterative = import_module("scipy.sparse.linalg")
_cg = cast("_CG", _iterative.cg)


class SlopeFactor:
    """One slope-only Gram factor, with no effects in its coordinates."""

    def __init__(
        self,
        residual: FloatArray,
        prepared: PreparedWeights,
        *,
        symmetric: bool = False,
        gram: FloatArray | None = None,
    ) -> None:
        if gram is None:
            weighted = checked_product(prepared.weights[:, None], residual)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                gram = residual.T @ weighted
                if symmetric:
                    gram = 0.5 * (gram + gram.T)
        self.gram = gram
        self.factor = np.linalg.cholesky(gram)

    def solve(self, right: FloatArray) -> FloatArray:
        """Apply the retained small factor without rebuilding it."""
        first = _triangular(self.factor, right, lower=True, check_finite=False)
        return _triangular(self.factor.T, first, lower=False, check_finite=False)


@dataclass
class JointVector:
    """A row index with its slopes and every original block's coefficients."""

    index: FloatArray
    slopes: FloatArray
    effects: list[FloatArray]

    def axpy(self, alpha: float, other: JointVector) -> JointVector:
        """Combine vectors without changing the caller's full-block gauge."""
        return JointVector(
            self.index + alpha * other.index,
            self.slopes + alpha * other.slopes,
            [a + alpha * b for a, b in zip(self.effects, other.effects, strict=True)],
        )


class WeightedJointMetric:
    """One current-weight numerical lifetime, with caller-owned admission rules."""

    def __init__(
        self,
        native: NativeProjection,
        design: FloatArray,
        prepared: PreparedWeights,
    ) -> None:
        if native.grouping is not prepared.grouping:
            raise ValueError("the joint projection belongs to another grouping")
        self.design, self.prepared = design, prepared
        self.step = NativeStep(native, prepared.weights)
        self.residual: FloatArray | None = None
        self.effects: tuple[FloatArray, ...] = ()
        self.small: SlopeFactor | None = None
        self._bound = False

    def bind_slopes(
        self,
        residual: FloatArray,
        effects: Sequence[FloatArray],
        *,
        symmetric: bool = False,
        gram: FloatArray | None = None,
    ) -> None:
        """Retain one checked slope projection and factor for all later actions."""
        if self._bound:
            raise ValueError("the weighted point already has its slope projection")
        small = None
        if self.design.shape[1]:
            small = (
                SlopeFactor(residual, self.prepared, symmetric=symmetric)
                if gram is None
                else SlopeFactor(residual, self.prepared, symmetric=symmetric, gram=gram)
            )
        self.residual, self.effects, self.small = residual, tuple(effects), small
        self._bound = True

    def row_slopes(self, right: FloatArray) -> FloatArray:
        """Use an actual row score, retaining signed scores on zero-weight rows."""
        assert self.residual is not None
        assert self.small is not None
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            normal = self.residual.T @ right
            if not np.isfinite(normal).all():
                raise FloatingPointError("the initial slope RHS is not representable")
            beta = self.small.solve(normal)
            if not np.isfinite(beta).all():
                raise FloatingPointError(
                    "the initial slope change is not representable"
                )
        return beta

    def projected_action(
        self, residual: FloatArray, rhs_effects: Sequence[FloatArray]
    ) -> JointVector:
        """Lift a checked working-row projection through the same slope factor."""
        column = residual[:, 0]
        effects = [a[:, 0] for a in rhs_effects]
        k = self.design.shape[1]
        slopes = np.zeros(k)
        if k:
            assert self.residual is not None
            assert self.small is not None
            right = self.residual.T @ (self.prepared.weights * column)
            slopes = self.small.solve(right)
            effects = [
                e - a @ slopes for e, a in zip(effects, self.effects, strict=True)
            ]
        index = self.design @ slopes if k else np.zeros(residual.shape[0])
        for block, values in zip(self.prepared.grouping.blocks, effects, strict=True):
            index = index + values[block.codes]
        if not (np.isfinite(index).all() and np.isfinite(slopes).all()):
            raise FloatingPointError("the absorbed step is not representable")
        return JointVector(index, slopes, effects)

    def native_batch(
        self,
        columns: FloatArray,
        *,
        tolerance: float,
        limit: int | None = None,
        role: str = "projection",
    ) -> NativeBatch | None:
        """Offer coefficients and actual flags using the same lazy weighted solver."""
        solver = self.step.solver()
        if solver is None:
            return None
        try:
            return self.step.projection.batch(
                solver,
                columns,
                tolerance=tolerance,
                limit=limit,
                calls=self.step.calls,
                role=role,
            )
        except _ERRORS:
            return None


@dataclass(frozen=True)
class DualWork:
    """Actual grouped-normal work, distinct from native LSMR iterations."""

    solves: int = 0
    matvecs: int = 0
    sweeps: int = 0
    visits: int = 0
    iterations: int = 0
    checks: int = 0
    method: str = "none"
    native_offers: int = 0
    native_accepts: int = 0


def _owned_codes(codes: IndexArray, n_rows: int, count: int) -> IndexArray:
    """Validate a metric's immutable group layout once, retaining its intp view."""
    checked = _reductions._codes(codes, n_rows, count)
    if (
        type(codes) is np.ndarray
        and codes.dtype == np.intp
        and codes.flags.c_contiguous
    ):
        return codes
    found: IndexArray = checked.astype(np.intp, copy=False)
    return found


class _DualNuisance:
    """One E'CE action and symmetric block-mean preconditioner, no FE factor."""

    def __init__(
        self,
        basis: CertificateBasis,
        prepared: PreparedWeights,
        scale: FloatArray,
        *,
        tolerance: float,
        max_sweeps: int,
        acceleration: bool,
        goals: FloatArray | None = None,
    ) -> None:
        self.basis, self.prepared, self.scale = basis, prepared, scale
        self.tolerance, self.max_sweeps = tolerance, max_sweeps
        self._sweep_stop = max_sweeps
        self.acceleration = acceleration
        self.goals = goals
        self.empty = np.empty((prepared.n_rows, 0))
        positions = basis.positions
        kept = tuple(pos >= 0 for pos in positions)
        self.blocks = tuple(
            (
                block,
                mask,
                pos[mask],
                _owned_codes(block.codes, prepared.n_rows, block.n_levels),
            )
            for block, pos, mask in zip(
                basis.grouping.blocks, positions, kept, strict=True
            )
        )
        count = len(self.blocks)
        self.forward = forward_order(count)
        self.symmetric = symmetric_order(count)
        self.symmetric_cost = 1 if count == 1 else 2
        self.solves = self.matvecs = self.sweeps = self.visits = 0
        self.iterations = self.checks = 0
        self.native_offers = self.native_accepts = 0
        shape = (basis.n_kept, basis.n_kept)
        self.operator = _iterative.LinearOperator(
            shape, matvec=self.multiply, dtype=np.float64
        )
        self.preconditioner = _iterative.LinearOperator(
            shape, matvec=self.precondition, dtype=np.float64
        )

    def begin_query(self) -> None:
        """Set a new per-query limit without clearing any attempted work."""
        self._sweep_stop = self.sweeps + self.max_sweeps

    def normal(self, alpha: FloatArray) -> FloatArray:
        self.matvecs += 1
        change = lift(self.basis, embed(self.basis, alpha))
        return self.fe_moment(checked_product(self.prepared.weights, change))

    def _group(self, values: FloatArray, codes: IndexArray, count: int) -> FloatArray:
        """Original row-order reduction of checked values on the fixed layout."""
        return _checked(
            lambda: _reductions._sum_rows(values, codes, count), "group sum"
        )

    def fe_moment(self, values: FloatArray) -> FloatArray:
        """Reduce fresh values while retaining each metric's checked group codes."""
        found = np.zeros(self.basis.n_kept)
        for block, kept, active, codes in self.blocks:
            found[active] = self._group(values, codes, block.n_levels)[kept]
        return found

    def multiply(self, value: FloatArray) -> FloatArray:
        return checked_quotient(
            self.normal(checked_quotient(value, self.scale)), self.scale
        )

    def precondition(self, value: FloatArray) -> FloatArray:
        """One actual symmetric walk of forced weighted block-mean updates."""
        right = checked_product(self.scale, value)
        alpha = self.walk(
            right,
            np.zeros(self.basis.n_kept),
            self.symmetric,
            self.symmetric_cost,
            cold=True,
        )
        return checked_product(self.scale, alpha)

    def walk(
        self,
        right: FloatArray,
        alpha: FloatArray,
        order: tuple[int, ...],
        cost: int,
        *,
        cold: bool = False,
    ) -> FloatArray:
        """Update only the changed block lift; do not rebuild all blocks per visit."""
        if self.sweeps + cost > self._sweep_stop:
            raise FloatingPointError("the dual block walk exceeds the RHS sweep budget")
        self.sweeps += cost
        fitted = (
            np.zeros(self.prepared.n_rows)
            if cold
            else lift(self.basis, embed(self.basis, alpha))
        )
        for slot in order:
            self.visits += 1
            block, kept, active, codes = self.blocks[slot]
            sums = self._group(
                checked_product(self.prepared.weights, fitted),
                codes,
                block.n_levels,
            )
            delta = checked_quotient(
                checked_difference(right[active], sums[kept]),
                self.prepared.totals[slot][kept],
            )
            previous = alpha[active]
            updated = checked_sum(previous, delta)
            by_level = np.zeros(block.n_levels)
            by_level[kept] = checked_difference(updated, previous)
            alpha[active] = updated
            fitted = checked_sum(fitted, by_level[block.codes])
        return alpha

    def iteration(self, _value: FloatArray) -> None:
        self.iterations += 1

    def solve(self, normal: FloatArray) -> FloatArray:
        """Solve a changed dual RHS; all corrections share the original allowance."""
        self.solves += 1
        right = checked_quotient(normal, self.scale)
        peak = float(np.max(np.abs(right)))
        if not peak:
            return np.zeros(self.basis.n_kept)
        if not self.acceleration:
            alpha = np.zeros(self.basis.n_kept)
            while self.sweeps < self._sweep_stop:
                alpha = self.walk(normal, alpha, self.forward, 1)
                self.iterations += 1
                if self.passing(alpha, right, peak):
                    return alpha
            raise FloatingPointError("the forward dual RHS sweep budget is exhausted")
        limit = (self._sweep_stop - self.sweeps) // self.symmetric_cost
        if not limit:
            raise FloatingPointError("the dual RHS sweep budget is exhausted")
        normalized = right / peak
        rtol = 32 * _EPS
        if self.goals is not None and (self.goals > 0).all():
            with np.errstate(over="ignore", under="ignore", invalid="raise"):
                ratio = float(np.min(self.goals) / peak)
                rtol = min(0.5, 0.5 * ratio / float(np.linalg.norm(normalized)))
        values, status = _cg(
            self.operator,
            normalized,
            M=self.preconditioner,
            rtol=rtol,
            maxiter=limit,
            callback=self.iteration,
        )
        alpha = checked_quotient(checked_product(values, np.asarray(peak)), self.scale)
        if not self.passing(alpha, right, peak):
            raise FloatingPointError(
                f"the dual FE normal check failed (CG status {status})"
            )
        return alpha

    def passing(self, alpha: FloatArray, right: FloatArray, peak: float) -> bool:
        """Fresh normal action, independent of the walk's updated row buffer."""
        self.checks += 1
        achieved = checked_quotient(self.normal(alpha), self.scale)
        error = np.abs(achieved - right)
        if self.goals is not None:
            return bool(np.all(error <= self.goals))
        return float(np.max(error)) <= min(self.tolerance, 128 * _EPS) * peak

    def work(self) -> DualWork:
        method = "cg_sgs" if self.acceleration else "forward"
        if self.native_accepts:
            method = "native_lsmr" + (f"+{method}" if self.solves else "")
        return DualWork(
            self.solves,
            self.matvecs,
            self.sweeps,
            self.visits,
            self.iterations,
            self.checks,
            method,
            self.native_offers,
            self.native_accepts,
        )


class GroupedJointAction:
    """Apply one positive metric to normal RHSs in the original joint basis.

    The caller supplies the square roots of the kept FE level totals in basis
    order. For a metric with slopes, bind the checked slope projection before
    applying an action. Call ``begin_query`` for independent original RHSs and
    share that allowance across their residual corrections.
    """

    def __init__(
        self,
        metric: WeightedJointMetric,
        basis: CertificateBasis,
        fe_scale: FloatArray,
        *,
        tolerance: float,
        max_sweeps: int,
        acceleration: bool,
        goals: FloatArray | None = None,
        coordinate_map: Callable[[CertificateBasis, tuple[FloatArray, ...]], FloatArray]
        | None = None,
    ) -> None:
        # The admitted basis belongs to the sample; NumericFit deliberately
        # detaches its grouping headers (and can lower an owned snapshot).
        # Keep the pre-existing grouped solver's admitted-layout contract.
        self.metric, self.design = metric, metric.design
        self.k = self.design.shape[1]
        self.dual = _DualNuisance(
            basis,
            metric.prepared,
            fe_scale,
            tolerance=tolerance,
            max_sweeps=max_sweeps,
            acceleration=acceleration,
            goals=goals,
        )
        self.x_coefficients: FloatArray | None = None
        self._native_rows = acceleration and bool((metric.prepared.weights > 0).all())
        self._convert = coordinates if coordinate_map is None else coordinate_map

    def begin_query(self) -> None:
        """Start an independent RHS budget, keeping metric state and total work."""
        self.dual.begin_query()

    def _canonical_x(self) -> FloatArray:
        """Map the full X effect state once for a grouped corrective RHS."""
        if self.x_coefficients is None:
            basis = self.dual.basis
            mapped = np.empty((basis.n_kept, self.k))
            for j in range(self.k):
                mapped[:, j] = self._convert(
                    basis, tuple(a[:, j] for a in self.metric.effects)
                )
            self.x_coefficients = mapped
        return self.x_coefficients

    def _native_row(
        self,
        normal: FloatArray,
        row_score: FloatArray,
        slope_change: FloatArray | None,
    ) -> FloatArray | None:
        """Offer native FE coefficients, checked against the original grouped RHS.

        The row score may only be a proposal for a corrective normal RHS. It
        never replaces that RHS or its independent check. A zero curvature row
        keeps the undivided grouped solve, including any nonzero score there.
        """
        if not self._native_rows:
            return None
        dual = self.dual
        try:
            if row_score.shape != (dual.prepared.n_rows,) or (
                slope_change is not None and slope_change.shape != row_score.shape
            ):
                return None
            right = checked_quotient(normal, dual.scale)
            peak = float(np.max(np.abs(right), initial=0))
            if not peak:
                return np.zeros(dual.basis.n_kept)
            working = checked_quotient(row_score, dual.prepared.weights)
            if slope_change is not None:
                working = checked_difference(working, slope_change)
            if not np.isfinite(working).all():
                return None
            dual.native_offers += 1
            batch = self.metric.native_batch(
                working[:, None],
                tolerance=min(dual.tolerance, 32 * _EPS),
                limit=dual.max_sweeps,
                role="joint FE RHS",
            )
            if batch is None or not all(batch.converged):
                return None
            effects = tuple(values[:, 0] for values in batch.coefficients)
            convert = self._convert
            alpha = (
                _NATIVE_COORDINATES(convert, dual.basis, effects)
                if type(convert) is CoordinateMap
                and "native_offer" not in vars(convert)
                and vars(CoordinateMap).get("native_offer") is _NATIVE_COORDINATES
                and _NATIVE_COORDINATES.__code__ is _NATIVE_COORDINATES_CODE
                else convert(dual.basis, effects)
            )
            if alpha is not None and dual.passing(alpha, right, peak):
                dual.native_accepts += 1
                return alpha
            return None
        except _ERRORS:
            return None

    def initial_action(self, normal: FloatArray, b: FloatArray) -> FloatArray:
        """Use the original row score without constructing canonical X effects."""
        if not self.k:
            offered = self._native_row(normal, b, None)
            return self.dual.solve(normal) if offered is None else offered
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            beta = self.metric.row_slopes(b)
            slope_change = self.design @ beta
        dual = self.dual
        slope_normal = moment(
            dual.empty,
            checked_product(dual.prepared.weights, slope_change),
            dual.basis,
        )
        target = checked_difference(normal[self.k :], slope_normal)
        alpha = self._native_row(target, b, slope_change)
        if alpha is None:
            alpha = dual.solve(target)
        return np.concatenate((beta, alpha))

    def action(
        self, normal: FloatArray, *, row_score: FloatArray | None = None
    ) -> FloatArray:
        """Solve a grouped correction without reconstructing its row preimage."""
        g = normal[self.k :]
        if not self.k:
            if row_score is not None:
                offered = self._native_row(g, row_score, None)
                if offered is not None:
                    return offered
            return self.dual.solve(g)
        small = self.metric.small
        assert small is not None
        mapped = self._canonical_x()
        beta = small.solve(normal[: self.k] - mapped.T @ g)
        if row_score is not None and self._native_rows:
            try:
                with np.errstate(over="raise", invalid="raise"):
                    slope_change = self.design @ beta
                slope_normal = self.dual.fe_moment(
                    checked_product(self.dual.prepared.weights, slope_change)
                )
                target = checked_difference(g, slope_normal)
                offered = self._native_row(target, row_score, slope_change)
                if offered is not None:
                    return np.concatenate((beta, offered))
            except _ERRORS:
                pass  # Only an optional row proposal; the grouped RHS remains.
        alpha = self.dual.solve(g)
        alpha = checked_difference(alpha, mapped @ beta)
        return np.concatenate((beta, alpha))
