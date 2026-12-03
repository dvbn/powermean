"""Start of a mixed fit solved with every fixed-effect block absorbed (R18, R58, R65).

A mixed fit cancels one block C and retains blocks R. With ``Z = [X, F_R]`` and
``B = M_C Z`` (ordinary centering in the cancelled groups), the index is
``q = B theta + c`` and the cancelled score is ``S = B' rho``
(:mod:`powermean.systems.cancelled`). Every matrix of the Newton step maps an index
change ``delta = B v`` to a row vector with zero sums in the cancelled groups, and the
coefficient vector is ``Z' u``:

    H v = B'[k delta - pi sum_g(k delta)]          (the package's ``jac_vec``)
    A v = B'[omega (delta - sum_g(pi delta))],     omega = pi T_g  (positive definite)

For ``u`` with zero group sums, ``A d = B' u`` is the normal equation of the weighted
least squares of ``y = u / omega`` on ``[X, D_C, F_R]`` with weights ``omega``: an
A-solve is the joint fits' weighted demeaning (:func:`powermean.fe.absorb.absorb`) with
the cancelled block passed as an ordinary block, followed by the slope regression on
the demeaned slopes. Its output is the slope change and ``delta = M_C(y - residual)``;
retained coefficients are never coordinates of the iteration. Newton directions solve
``H d = S`` by GMRES left-preconditioned by the A-solve, in the representation
``(d_beta, delta)`` with the inner product ``sum omega delta^2``.

The same demeaning workspace serves the startup solve and the root Newton direction.
The startup point is mapped to the admitted chart, then the ordinary route applies
its stopping test and certificate. A proposed Newton direction must pass the
original identified equations before the root route uses it.

The weighted demeaning sits behind :class:`Demeaning`, the interface of Item 4 of the
solver study (reports/PROTO-R48.md): built once from the effect blocks, reweighted per
step, slopes demeaned once per weights, single vectors demeaned later with a caller
tolerance that has an absolute floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator

from powermean.fe.absorb import AbsorptionState, absorb
from powermean.fe.absorb_numeric import PreparedWeights, prepare_weights
from powermean.fe.cancel import segment_sum, to_sorted
from powermean.fe.groups import Grouping, encode_blocks
from powermean.model.variance import FloatArray, PowerVariance, Variance
from powermean.solve.absorbed_dense_factor import DenseLU, dense_factorized
from powermean.solve.cancelled_gamma import (
    GMRES_RESTART,
    INVERSE_ERRORS,
    GammaInverse,
    bounded_gmres,
    inverse_available,
)
from powermean.solve.cancelled_records import resolve_absorbed_options
from powermean.solve.group_mean_start import cancelled_group_mean_start
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.warm_joint_native import (
    _NATIVE_ERRORS,
    NativeProjection,
    NativeStep,
)
from powermean.systems._cancel_rows import group_residuals, row_components
from powermean.systems.admitted import CapturedFit
from powermean.systems.identified import IdentifiedState

__all__ = ["AbsorbedStart", "Demeaning", "MixedNewton", "absorbed_start"]

# Weighted demeaning: the joint fits' realization (accelerated, sweep budget of the
# joint default ``absorb_max_sweeps``).
MAX_SWEEPS = 20000
# LSMR proposals are checked by the original weighted projector. Their work
# is recorded independently from that projector's block sweeps.
NATIVE_PROJECTION_LIMIT = 80
# Accuracy of a demeaning: relative to the scale of its input, tied to the outer
# forcing term (a hundredth of it), never tighter than this floor.  The floor is the
# absolute tolerance the study names as missing: no demeaning is asked for more
# than the outer iteration can use.
DEMEAN_RTOL = 1e-12
INNER_FRACTION = 1e-2
# Routing by operation counts (an internal routing device; the same data take the
# same route on every machine). The absorbing iteration's work is counted as
# passes x rows x blocks (one pass touches every row of every block); the dense
# route's as d^3 at the identified dimension d (its factorizations of H, the merit
# metric and the certificate). The start is taken only where
#     sweeps x rows x blocks <= ROUTE_RATIO x d^3,
# with ``passes`` those of the first A-solve. Before any work the same test runs
# with one sweep (the least an A-solve can take): fits where even that loses keep
# the dense route without building the absorber. ROUTE_RATIO is dimensionless: the
# demeanings of a start (53 to 195 on the MIXFAST designs, taken as 100) times the
# ratio of the cost of one dense flop-unit to one row-block visit, measured on the
# designs as 2.4e-3 (dense route 1.7e-10 per d^3 against a row-block visit 7e-8,
# same machine); hence 2.4e-5.
ROUTE_RATIO = 2.4e-5
# Outer iteration.
MAX_OUTER = 60
GMRES_MAX = 60
# Relative residual of a direction: tighter than the forcing term only to this.
GMRES_RTOL = 1e-10
# Check the unpreconditioned identified equations after the Krylov action.
ROOT_EQUATION_RTOL = 1e-8
INDEX_STOP = 1e-12
# Stop when the A-whitened score S'A^-1 S is below this times sum(omega) (the scale
# of the cancelled moments); the route's own test and certificate then decide.
DECREMENT_STOP = 1e-22
# A line search that fails below this decrement is at the rounding level of ||S||^2.
ROUNDING_STOP = 1e-16
ARMIJO = 1e-4
MAX_HALVINGS = 40
# Chart reconstruction: B_id theta must reproduce the index to this relative accuracy.
CHART_RTOL = 1e-10


@dataclass
class DemeaningWork:
    """Counts of the absorbing work (calls and sweeps) of one start."""

    calls: int = 0
    sweeps: int = 0
    last_passes: int = 0
    failed: int = 0
    gmres: list[int] = field(default_factory=list)
    outer: int = 0
    evaluations: int = 0
    chart_gap: float = 0.0
    predicted: tuple[float, float] = (0.0, 0.0)
    native_setups: int = 0
    native_calls: int = 0
    native_iterations: int = 0


class Demeaning:
    """Weighted demeaning over fixed effect blocks (Item 4 of the solver study).

    Built once from integer codes of every block (rows in one fixed order); per outer
    step :meth:`reweight` binds positive row weights; :meth:`demean` demeans columns
    with those weights and a caller tolerance with an absolute floor. It returns the
    residual and, by code, the block coefficients of the fitted component, which the
    absorption carries anyway; the mixed step uses those of the retained blocks to
    keep its index exactly in the range of the design.
    """

    def __init__(
        self,
        blocks: list[np.ndarray],
        work: DemeaningWork,
        controls: AbsorbedOptions | None = None,
        *,
        slope_count: int = 0,
    ) -> None:
        names = tuple(f"b{j}" for j in range(len(blocks)))
        self.grouping: Grouping = encode_blocks(list(blocks), names=names)
        self.labels = [
            np.asarray(block.levels, dtype=np.intp) for block in self.grouping.blocks
        ]
        self.sizes = [int(np.max(codes)) + 1 for codes in blocks]
        self.work = work
        self.controls = controls
        self.slope_columns = tuple(f"c{j}" for j in range(slope_count))
        self._projection = (
            NativeProjection(self.grouping, self.slope_columns)
            if controls is not None and controls.absorb_acceleration
            else None
        )
        self._native: NativeStep | None = None
        self._slope_seed: AbsorptionState | None = None
        self._prepared: PreparedWeights | None = None

    def reweight(self, weights: FloatArray) -> None:
        """Bind new positive row weights."""
        self._native = None
        self._prepared = None
        self._prepared = prepare_weights(self.grouping, weights)
        if self._projection is not None:
            self._native = NativeStep(self._projection, self._prepared.weights)

    def _native_proposal(
        self,
        values: FloatArray,
        columns: tuple[str, ...],
        rtol: float,
        *,
        slopes: bool,
    ) -> AbsorptionState | None:
        seed = self._slope_seed if slopes else None
        point = self._native
        if point is None or (not slopes and values.shape[1] != 1):
            return seed
        assert self.controls is not None
        limit = min(NATIVE_PROJECTION_LIMIT, self.controls.absorb_max_sweeps)
        attempted, before = point._attempted, len(point.calls)
        solver = point.solver()
        if not attempted:
            self.work.native_setups += 1
        if solver is None:
            return seed
        tolerance = max(8.0 * float(np.finfo(float).eps), min(1e-2, 0.1 * rtol))
        try:
            if slopes:
                return point.projection.slopes(
                    solver,
                    values,
                    seed,
                    tolerance=tolerance,
                    limit=limit,
                    calls=point.calls,
                )
            coefficients = point.projection.rhs(
                solver,
                values[:, 0],
                tolerance=tolerance,
                limit=limit,
                calls=point.calls,
            )
            return AbsorptionState(self.grouping, columns, coefficients)
        except MemoryError:
            self._native = None
            return seed
        except _NATIVE_ERRORS:
            return seed
        finally:
            new_calls = point.calls[before:]
            self.work.native_calls += len(new_calls)
            self.work.native_iterations += sum(
                sum(call.iterations) for call in new_calls
            )

    def demean(
        self, values: FloatArray, *, rtol: float, atol: float, slopes: bool = False
    ) -> tuple[FloatArray, list[FloatArray]]:
        """Residual of ``values`` (n by k) and each block's coefficients (L_b by k).

        The tolerance is the maximum absolute weighted group mean, at most
        ``max(rtol * scale, atol)`` with ``scale`` the largest input entry.
        """
        assert self._prepared is not None
        scale = float(np.max(np.abs(values))) if values.size else 0.0
        tolerance = max(rtol * scale, atol, np.finfo(float).tiny)
        columns = (
            self.slope_columns
            if slopes
            else tuple(f"c{j}" for j in range(values.shape[1]))
        )
        previous_iterations = self.work.native_iterations
        seed = self._native_proposal(values, columns, rtol, slopes=slopes)
        result = absorb(
            values,
            self._prepared,
            columns,
            tolerance=tolerance,
            max_sweeps=(
                MAX_SWEEPS if self.controls is None else self.controls.absorb_max_sweeps
            ),
            acceleration=self.controls is None or self.controls.absorb_acceleration,
            state=seed,
            _allow_direct=self.controls is None,
        )
        self.work.calls += 1
        self.work.sweeps += result.sweeps
        # Each LSMR iteration applies the design and its transpose once.
        self.work.last_passes = result.sweeps + 2 * (
            self.work.native_iterations - previous_iterations
        )
        if not result.converged:
            self.work.failed += 1
            raise _DeclinedError("demeaning did not converge")
        if slopes and self._native is not None:
            self._slope_seed = result.state
        # The grouping numbers levels by first occurrence; the caller's codes are
        # its labels, so each coefficient row is moved to its label.
        coefficients = []
        for labels, size, a in zip(
            self.labels, self.sizes, result.state.coefficients, strict=True
        ):
            placed = np.zeros((size, a.shape[1]), dtype=np.float64)
            placed[labels] = a
            coefficients.append(placed)
        return result.residual, coefficients


class _DeclinedError(Exception):
    """The absorbed start declines; the caller runs the base route."""


@dataclass(frozen=True)
class AbsorbedStart:
    """The identified start and the work that produced it."""

    theta: FloatArray
    work: DemeaningWork


# A vector of the iteration: full-column coefficients and their index image B v.
Vector = tuple[FloatArray, FloatArray]


class _Mixed:
    """The cancelled equation in sorted rows, at full-column coefficients."""

    max_evaluations: int  # the caller's evaluation budget, set before any solve

    def __init__(
        self,
        capture: CapturedFit,
        work: DemeaningWork,
        controls: AbsorbedOptions | None = None,
    ) -> None:
        geometry = capture.admission.geometry
        design = geometry.design
        structure = design.structure
        self.capture = capture
        self.structure = structure
        self.design = design
        self.codes = structure.sorted_codes
        # M_C X on the slopes the geometry identified (sorted rows); a slope it
        # dropped keeps coefficient zero, as in the identified chart.
        self.kept = np.asarray(geometry.kept_slope_indices, dtype=np.intp)
        self.n_slopes = design.n_slopes
        self.x = design.centered_slopes[:, self.kept]
        self.k = self.x.shape[1]
        self.identified = geometry.n_identified
        self.routed = False
        blocks = [np.asarray(self.codes)] + [
            np.asarray(c) for c in structure.retained_sorted_codes
        ]
        self.demeaning = Demeaning(blocks, work, controls, slope_count=self.k)
        self.work = work
        self.xt = np.zeros((structure.n_rows, 0))
        self.ax = np.zeros((design.n_columns - self.n_slopes, 0))
        self.gram = np.zeros((0, 0))
        self.gram_factor: DenseLU | None = None

    def gsum(self, values: FloatArray) -> FloatArray:
        return segment_sum(self.structure, values)

    @cached_property
    def start_rows(
        self,
    ) -> tuple[FloatArray, FloatArray, FloatArray, NDArray[np.bool_]]:
        """Keep separate row buffers only for the legacy standalone start."""
        structure, capture = self.structure, self.capture
        outcome = to_sorted(structure, np.asarray(capture.z, dtype=np.float64))
        weights = capture.obs_weights
        log_weights = (
            np.zeros(structure.n_rows)
            if weights is None
            else np.log(to_sorted(structure, np.asarray(weights, dtype=np.float64)))
        )
        offset = capture.centered_offset
        base = (
            np.zeros(structure.n_rows)
            if offset is None
            else to_sorted(structure, np.asarray(offset, dtype=np.float64))
        )
        return outcome, log_weights, base, structure.counts[self.codes] == 1

    def state(self, theta: FloatArray, variance: Variance) -> dict[str, FloatArray]:
        self.work.evaluations += 1
        if self.work.evaluations > self.max_evaluations:
            raise _DeclinedError("evaluation budget")
        outcome, log_weights, base, singleton = self.start_rows
        q = base + self.design.matvec_sorted(theta)
        rows = row_components(outcome, q, log_weights, variance)
        group_w, group_t = self.gsum(rows.w), self.gsum(rows.t)
        pi, rho, k = group_residuals(rows, group_w, group_t, self.codes)
        rho = np.array(rho)
        rho[singleton] = 0.0
        omega = pi * group_t[self.codes]
        return {"pi": pi, "rho": rho, "k": k, "omega": omega}

    def score(self, rho: FloatArray) -> FloatArray:
        return self.design.rmatvec_sorted(rho)

    def _retained(self, coefficients: list[FloatArray]) -> FloatArray:
        return np.concatenate(coefficients[1:], axis=0)

    def prepare(self, st: dict[str, FloatArray], rtol: float) -> None:
        omega = st["omega"]
        self.demeaning.reweight(omega)
        if self.k:
            self.xt, coefficients = self.demeaning.demean(
                self.x, rtol=rtol, atol=0.0, slopes=True
            )
            self.ax = self._retained(coefficients)
            self.gram = self.xt.T @ (omega[:, None] * self.xt)
            if self.demeaning.controls is not None:
                _, self.gram_factor = dense_factorized(self.gram)
                if self.gram_factor is None:
                    raise _DeclinedError("the within slope Gram did not factor")

    def full(self, slopes: FloatArray, retained: FloatArray) -> FloatArray:
        out = np.zeros(self.design.n_columns)
        out[self.kept] = slopes
        out[self.n_slopes :] = retained
        return out

    def a_solve(self, st: dict[str, FloatArray], u: FloatArray, rtol: float) -> Vector:
        """A^-1 B'u for a row vector ``u`` with zero group sums, and its image."""
        omega = st["omega"]
        y = u / omega
        yt, coefficients = self.demeaning.demean(y[:, None], rtol=rtol, atol=0.0)
        retained = self._retained(coefficients)[:, 0]
        if self.k:
            if self.gram_factor is None:
                db = np.linalg.solve(self.gram, self.xt.T @ (omega * yt[:, 0]))
            else:
                # This is the original row RHS. Within X is orthogonal to the
                # projected FE part of y, so the weighted residual is redundant.
                db = self.gram_factor.solve(self.xt.T @ u)
            retained = retained - self.ax @ db
        else:
            db = np.zeros(0)
        v = self.full(db, retained)
        return v, self.design.matvec_sorted(v)

    def u_jac(self, st: dict[str, FloatArray], delta: FloatArray) -> FloatArray:
        s = st["k"] * delta
        return s - st["pi"] * self.gsum(s)[self.codes]

    def start_direction(
        self, st: dict[str, FloatArray], opening: Vector, tol: float, rtol: float
    ) -> Vector:
        """Try the swept action and retain the full projection fallback."""
        try:
            offered = self._swept_start(st, opening, tol, rtol)
            if offered is not None:
                return offered
        except (_DeclinedError, *INVERSE_ERRORS):
            pass
        return self.gmres(st, opening, tol, rtol)

    def _swept_start(
        self, st: dict[str, FloatArray], opening: Vector, tol: float, rtol: float
    ) -> Vector | None:
        geometry = self.capture.admission.geometry
        omega = st["omega"]
        inverse = GammaInverse(geometry, omega, MAX_SWEEPS, weight=omega)
        rhs = geometry.expand_transpose(self.score(st["rho"]))
        scale = float(np.max(np.abs(rhs), initial=0.0))
        if not scale:
            return None

        def action(values: FloatArray) -> FloatArray:
            weighted = self.u_jac(st, inverse.index(values))
            return geometry.expand_transpose(self.score(weighted))

        shape = (rhs.size, rhs.size)
        change, status, iterations = bounded_gmres(
            LinearOperator(shape, matvec=action, dtype=np.float64),
            rhs / scale,
            LinearOperator(shape, matvec=inverse.sweep, dtype=np.float64),
            initial=geometry.reduce(opening[0]) / scale,
            rtol=0.1 * tol,
            limit=GMRES_MAX,
        )
        if status:
            return None
        full = geometry.expand(change * scale)
        index = self.design.matvec_sorted(full)
        residual = st["rho"] - self.u_jac(st, index)
        # Verify once in the same weighted image norm as the original projected
        # Krylov solve. Each preceding iteration used just one symmetric sweep.
        _, error = self.a_solve(st, residual, rtol)
        beta = float(np.sum(omega * opening[1] * opening[1]))
        error_sq = float(np.sum(omega * error * error))
        if not error_sq <= tol * tol * beta:
            return None
        self.work.gmres.append(iterations)
        return full, index

    def gmres(
        self, st: dict[str, FloatArray], r0: Vector, tol: float, rtol: float
    ) -> Vector:
        """H d = S as A^-1 H d = A^-1 S, inner product sum omega delta^2."""
        omega = st["omega"]

        def ip(a: Vector, b: Vector) -> float:
            return float(np.sum(omega * a[1] * b[1]))

        beta = np.sqrt(ip(r0, r0))
        if not beta > 0:
            return np.zeros_like(r0[0]), np.zeros_like(r0[1])
        basis = [(r0[0] / beta, r0[1] / beta)]
        h = np.zeros((GMRES_MAX + 1, GMRES_MAX))
        y = np.zeros(1)
        steps = 0
        history: list[float] = []
        for m in range(GMRES_MAX):
            steps = m + 1
            wv, wd = self.a_solve(st, self.u_jac(st, basis[m][1]), rtol)
            for i in range(m + 1):
                hij = ip((wv, wd), basis[i])
                h[i, m] = hij
                wv, wd = wv - hij * basis[i][0], wd - hij * basis[i][1]
            norm = np.sqrt(ip((wv, wd), (wv, wd)))
            h[m + 1, m] = norm
            e1 = np.zeros(m + 2)
            e1[0] = beta
            y = np.linalg.lstsq(h[: m + 2, : m + 1], e1, rcond=None)[0]
            res = np.linalg.norm(h[: m + 2, : m + 1] @ y - e1) / beta
            history.append(res)
            stalled = m >= 10 and res > 0.5 * history[-11]
            if res < tol or stalled or not norm > 1e-300 * beta:
                break
            basis.append((wv / norm, wd / norm))
        self.work.gmres.append(steps)
        dv = sum(y[i] * basis[i][0] for i in range(len(y)))
        dd = sum(y[i] * basis[i][1] for i in range(len(y)))
        return np.asarray(dv, dtype=np.float64), np.asarray(dd, dtype=np.float64)


class MixedNewton:
    """Fit-owned positive A-solve and the original identified Newton equations."""

    def __init__(self, capture: CapturedFit, controls: AbsorbedOptions) -> None:
        self.capture = capture
        self.controls = controls
        self._workspace: _Mixed | None = None
        geometry = capture.admission.geometry
        self._projection_affordable = _affordable(
            2,
            geometry.structure.n_rows,
            1 + len(geometry.structure.block_sizes),
            geometry.n_identified,
        )

    def direction(
        self, state: IdentifiedState, score_tolerance: float
    ) -> FloatArray | None:
        """Solve the actual J step, declining unless its original equations pass."""
        geometry = self.capture.admission.geometry
        if (
            state.design is not geometry
            or not geometry.design.structure.block_sizes
            or geometry.selected_columns is None
        ):
            return None
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return self._direction(state, score_tolerance)
        except (
            _DeclinedError,
            FloatingPointError,
            MemoryError,
            ValueError,
            np.linalg.LinAlgError,
        ):
            self._workspace = None
            return None

    def _direction(
        self, state: IdentifiedState, score_tolerance: float
    ) -> FloatArray | None:
        rows = state.full_state
        geometry = state.design
        pi = rows.pi
        omega = pi * rows.group_t[geometry.structure.sorted_codes]
        if not (omega > 0).all():
            return None
        original = state.score
        scale = float(np.max(np.abs(original), initial=0.0))
        if not scale:
            return None
        # Near the native stop the row RHS can be almost fully absorbed. Allow
        # an absolute error below the requested stopping tolerance, while
        # still checking the unpreconditioned identified equations.
        goal = INNER_FRACTION * score_tolerance
        threshold = max(goal, ROOT_EQUATION_RTOL * scale)
        if inverse_available(geometry, self.controls):
            offered = self._swept_direction(state, omega, threshold)
            if offered is not None:
                return offered
            # A full projection per Krylov step is a second, costlier
            # attempt. Let the original factor decide if even the first
            # two projected passes would cost more than the factor.
            if not self._projection_affordable:
                return None
        mixed = self._workspace
        if mixed is None:
            mixed = _Mixed(self.capture, DemeaningWork(), self.controls)
            self._workspace = mixed
        metric = {"pi": pi, "k": rows.k, "omega": omega}
        tolerance = min(DEMEAN_RTOL, self.controls.absorb_tol_final)
        forcing = max(GMRES_RTOL, min(INNER_FRACTION, goal / scale))
        mixed.prepare(metric, tolerance)
        opening = mixed.a_solve(metric, rows.rho, tolerance)
        _route(mixed)
        full, _ = mixed.gmres(metric, opening, forcing, tolerance)
        found = geometry.reduce(full)
        error = np.max(np.abs(state.jac_vec(found) - original))
        return found if error <= threshold else None

    def _swept_direction(
        self, state: IdentifiedState, omega: FloatArray, threshold: float
    ) -> FloatArray | None:
        try:
            sweeps = self.controls.absorb_max_sweeps
            if not self._projection_affordable:
                # A cheap factored fallback warrants just one GMRES restart
                # cycle. One inverse application is a symmetric pair of passes.
                sweeps = min(sweeps, 2 * GMRES_RESTART)
            inverse = GammaInverse(state.design, omega, sweeps, weight=omega)
            found = inverse.solve(state.score, state.jac_vec, action="general")
            if found is not None:
                error = np.max(np.abs(state.jac_vec(found) - state.score))
                if error <= threshold:
                    return found
        except INVERSE_ERRORS:
            pass
        return None


def _affordable(passes: int, rows: int, blocks: int, identified: int) -> bool:
    """Whether the estimated absorbing work stays below the dense work."""
    return passes * rows * blocks <= ROUTE_RATIO * float(identified) ** 3


def _route(mixed: _Mixed) -> None:
    """Decline where the first A-solve predicts more work than dense work."""
    rows = mixed.structure.n_rows
    blocks = 1 + len(mixed.structure.block_sizes)
    passes = max(1, mixed.work.last_passes)
    mixed.work.predicted = (
        float(passes * rows * blocks),
        ROUTE_RATIO * float(mixed.identified) ** 3,
    )
    if not _affordable(passes, rows, blocks, mixed.identified):
        raise _DeclinedError("cost")


def _solve(
    mixed: _Mixed, variance: Variance, theta: FloatArray, budget: int
) -> FloatArray:
    """Damped inexact Newton on S(theta) = 0 from ``theta``; Armijo on ||S||^2."""
    forcing = 1e-2
    st = mixed.state(theta, variance)
    score = mixed.score(st["rho"])
    merit = float(score @ score)
    for _ in range(MAX_OUTER):
        rtol = max(DEMEAN_RTOL, INNER_FRACTION * forcing)
        mixed.prepare(st, rtol)
        r0 = mixed.a_solve(st, st["rho"], rtol)
        if not mixed.routed:
            mixed.routed = True
            _route(mixed)
        dec = float(st["rho"] @ r0[1])
        total = float(st["omega"].sum())
        if dec <= DECREMENT_STOP * total:
            return theta
        if mixed.work.outer >= budget:
            # The caller's iteration budget (``max_iter``) bounds this solve too.
            raise _DeclinedError("iteration budget")
        mixed.work.outer += 1
        forcing = min(1e-2, np.sqrt(max(dec, 0.0) / total))
        # At the merit's rounding threshold the coordinate sweep routinely
        # fails the projected residual check. Use the full projection directly.
        near = dec <= ROUNDING_STOP * total
        direction = mixed.gmres if near else mixed.start_direction
        dv, dd = direction(st, r0, max(GMRES_RTOL, forcing), rtol)
        step, accepted = 1.0, False
        for _ in range(MAX_HALVINGS):
            trial = theta + step * dv
            try:
                st_trial = mixed.state(trial, variance)
            except FloatingPointError:
                step *= 0.5
                continue
            s_trial = mixed.score(st_trial["rho"])
            merit_trial = float(s_trial @ s_trial)
            if merit_trial <= (1 - 2 * ARMIJO * step) * merit:
                accepted = True
                break
            step *= 0.5
        _, _, base, _ = mixed.start_rows
        scale = max(
            1.0, float(np.max(np.abs(base + mixed.design.matvec_sorted(theta))))
        )
        if not accepted:
            # At the rounding level of the merit the route polishes the point.
            if near or merit == 0.0 or float(np.max(np.abs(dd))) <= INDEX_STOP * scale:
                return theta
            raise _DeclinedError("line search")
        theta = trial
        if float(np.max(np.abs(step * dd))) <= INDEX_STOP * scale:
            return theta
        st, merit = st_trial, merit_trial
    raise _DeclinedError("iteration limit")


def _chart(mixed: _Mixed, capture: CapturedFit, theta: FloatArray) -> FloatArray:
    """Identified coordinates of full-column ``theta``, which must rebuild its index."""
    geometry = capture.admission.geometry
    identified = geometry.reduce(theta)
    index = mixed.design.matvec_sorted(theta)
    rebuilt = mixed.design.matvec_sorted(geometry.expand(identified))
    gap = float(np.max(np.abs(rebuilt - index)))
    mixed.work.chart_gap = gap
    if not gap <= CHART_RTOL * max(1.0, float(np.max(np.abs(index)))):
        raise _DeclinedError("chart reconstruction")
    return np.asarray(identified, dtype=np.float64)


def absorbed_start(
    capture: CapturedFit,
    variance: Variance,
    *,
    gamma_only: bool,
    max_iter: int,
    max_evaluations: int,
) -> AbsorbedStart | None:
    """The identified start of a mixed fit, solved by absorption; None to decline.

    The Gamma (tau = 2) equation is solved first from group means; unless
    ``gamma_only``, the target equation is then solved from the
    Gamma point; its outer steps and its equation evaluations stay within
    ``max_iter`` and ``max_evaluations`` (the caller charges them to the route it
    starts). Only fits
    with retained blocks and an exact column selection are taken.
    """
    geometry = capture.admission.geometry
    structure = geometry.design.structure
    blocks = 1 + len(structure.block_sizes)
    if (
        not structure.block_sizes
        or geometry.selected_columns is None
        or not _affordable(1, structure.n_rows, blocks, geometry.n_identified)
    ):
        return None
    work = DemeaningWork()
    try:
        with np.errstate(over="raise", invalid="raise", divide="ignore"):
            mixed = _Mixed(capture, work, resolve_absorbed_options(None))
            mixed.max_evaluations = max_evaluations
            outcome, log_weights, base, _ = mixed.start_rows
            full = cancelled_group_mean_start(
                capture, full=True, sorted_rows=(outcome, log_weights, base)
            )
            full = _solve(mixed, PowerVariance(2.0), full, max_iter)
            if not gamma_only:
                full = _solve(mixed, variance, full, max_iter)
            theta = _chart(mixed, capture, full)
    except (
        _DeclinedError,
        FloatingPointError,
        MemoryError,
        ValueError,
        np.linalg.LinAlgError,
    ):
        return None
    if not np.all(np.isfinite(theta)):
        return None
    return AbsorbedStart(theta, work)
