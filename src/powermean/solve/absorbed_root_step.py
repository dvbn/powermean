"""The absorbed step of the joint root solve outside ``tau in [1, 2]`` (R48, R73, R76).

The fixed effects are partialled out by weighted demeaning, as Stata's ``reghdfe``-based
commands do; no system that includes the fixed effects is formed or factored here.  At a
state of the joint equations with fresh rows ``b = a r`` (the score), ``C = a c`` (the
observed curvature, signed outside ``[1, 2]``) and ``W = a w > 0`` (the expected
curvature), ``B = [X, D]`` the slopes and the indicators of every block:

``P_W(v)``, the ``W``-weighted projection of an ``n``-vector onto the span of ``B``:
the columns ``X`` (once per step) and ``v`` are demeaned under ``W`` (``Xt``, ``vt``,
with their block coefficients; see "Demeaning" below), then
``beta = (Xt' W Xt)^-1 Xt' W vt`` from the ``k``-square Cholesky factor of the slopes
alone, and ``P_W(v) = X beta + lift(e)``, ``e = a_v - a_X beta`` per block.

The IRLS step (positive definite, Stata's step): ``F d = S`` with ``F = B' diag(W) B``,
whose index is ``P_W(b / W)``.

The Newton step ``H d = S``, ``H = B' diag(C) B``: conjugate gradients preconditioned
by ``F`` in the coordinates of the index, each iteration one product with ``H`` (row
products ``C p``) and one projection ``P_W``.  ``<u, P_W(C v / W)>_W = u' C v`` on the
span, so the preconditioned operator is self-adjoint in the ``W`` inner product.  A
direction of nonpositive curvature ``p' C p <= 0`` shows that ``H`` is not positive
definite: the step is then the IRLS step.  The iteration stops when ``sqrt(g'z) <= eta
sqrt(g_0'z_0)``, ``eta = min(1e-2, max(f, (g_0'z_0 / |L|)^(1/4)))``, or after
:data:`MAX_CG` iterations with the last iterate.  ``g_0'z_0 / |L|`` is the squared
relative size of the moment, so ``eta`` is of the order of the square root of the
relative moment: an inexact Newton forcing term of convergence order 1.5 (Dembo,
Eisenstat and Steihaug), which does not solve the early steps' equations to the
accuracy only the last steps need.  The floor
``f`` is the safeguard against oversolving of inexact Newton methods (Eisenstat and
Walker): ``f = 0.5 tol / r`` with ``r = max |S| / unit`` the quantity of the native
test and ``tol`` its ``gradient_tol``, while the native test does not hold (no step
need solve its equation beyond what the test asks); ``f = 0`` once it holds, where
the certified stop asks the full certificate of the next points.

Inner accuracy (D2).  The residual ``g`` of the iteration is updated by its exact
recurrence and every iterate is a vector of the span with its own coordinates (its
index is formed from its slopes and block coefficients), so the accuracy of a
projection changes only the preconditioner, never the step's equation: each
projection of a step column is a demeaning to :data:`INNER_FRACTION` times the
forcing term of the step, at least :data:`INNER_FLOOR`.  The first projection of a
step uses the forcing term of the previous step (the largest, :data:`MAX_FORCING`, at
the first step).  The preconditioner then varies between iterations, so the
directions are updated by the flexible (Polak-Ribiere) rule, restarted where it is
negative.

Demeaning.  ``within`` (``within-py``, the package's log-OLS absorber,
:mod:`powermean.fe.absorb_within`) solves the weighted normal equations of the
indicators by LSMR with its diagonal (Jacobi) preconditioner only, so that nothing
is factored: the slope columns together to the relative normal-equation residual
:data:`SLOPE_LSMR`, a step column to the inner accuracy above.  The fitted component
is formed here from its block coefficients.  The fit retains the native group
layout, and all native demeaning calls at one weighted point share its solver.
Where ``within`` raises, does not converge or returns a value that is not finite,
the package's absorber
(:mod:`powermean.fe.absorb`) demeans the columns: the slopes to its
``absorb_tol_final``, from the coefficients of the previous step's slope demeaning
(Stata's reuse of the within-transformed variables), a step column to the inner
accuracy relative to its opening group means, never below the rounding of a mean
(:data:`ROUNDING_MEAN`). A finite native slope offer can seed that same absorber
when its original group means are closer to zero than the previous step's at the
current weights. If that attempt fails, the previous step's seed is used as before.
Only the absorber's failure on the original fallback is a failed absorption.

The step's effects are mapped to the kept coordinates of the accepted basis by
:func:`~powermean.fe.certificate_coordinates.coordinates`, so that the root solve keeps
its points, its stopping test and its certificate.  An absorption that does not
converge raises :class:`AbsorptionFailedError`: the root solve then runs the factored
root stage as the fallback (:mod:`powermean.solve.absorbed_root`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from powermean.fe.absorb import AbsorptionResult, AbsorptionState, absorb
from powermean.fe.absorb_numeric import (
    Coefficients,
    candidate,
    fresh_check,
    prepare_weights,
)
from powermean.fe.certificate_basis import CertificateBasis
from powermean.fe.certificate_coordinates import coordinates
from powermean.fe.groups import Grouping
from powermean.model.variance import FloatArray
from powermean.solve.factorization import SingularJacobianError
from powermean.solve.joint_weighted_metric import JointVector, WeightedJointMetric
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.warm_joint_native import NativeProjection

# The largest number of conjugate-gradient iterations of one Newton step.
MAX_CG = 50
# The largest forcing term of the inexact Newton step.
MAX_FORCING = 1e-2
# The demeaning of a single column of a step ends at a fraction of its opening
# largest group mean (its group means vanish at a root, so an absolute tolerance
# would stop it before it starts): INNER_FRACTION times the step's forcing term, at
# least INNER_FLOOR, and never below the rounding of a mean.
INNER_FRACTION = 0.1
INNER_FLOOR = 1e-10
# The slope columns are demeaned by ``within`` to this relative normal-equation
# residual (``fe.absorb_within.TOLERANCE``, the package's other use of it).
SLOPE_LSMR = 1e-12
ROUNDING_MEAN = 64.0 * float(np.finfo(np.float64).eps)


class AbsorptionFailedError(SingularJacobianError):
    """A demeaning of the absorbed step did not converge: the factored fallback runs."""


class IndefiniteStepError(SingularJacobianError):
    """The Newton step of a path stage met nonpositive curvature (no IRLS step there).

    On the path in the power the corrector is Newton's: a direction of nonpositive
    curvature shows that the point has left the neighborhood of the branch where
    ``H`` is positive definite, and the stage fails (its interval is bisected).
    """


@dataclass(frozen=True)
class AbsorbedStep:
    """The record of one absorbed step: its kind and its work.

    ``kind`` is ``"newton"`` (the CG Newton step converged to its forcing term),
    ``"newton_limit"`` (the CG iteration reached :data:`MAX_CG`; its last iterate),
    or ``"irls"`` (nonpositive curvature met; the IRLS step).  ``cg`` counts the CG
    iterations, ``demeanings`` the columns demeaned, ``sweeps`` the absorber's sweeps;
    ``forcing`` is the step's forcing term, ``lsmr`` the iterations of ``within``
    and ``slopes`` the coefficients of its slope demeaning, the start of the next
    step's absorber where ``within`` declines (module docstring). Its original
    column scaling can reconstruct that state once for expected bread.
    """

    tau: float
    kind: str
    cg: int
    demeanings: int
    sweeps: int
    forcing: float = MAX_FORCING
    lsmr: int = 0
    slopes: AbsorptionState | None = None
    slope_scale: FloatArray | None = None


class _Projector:
    """The exterior solver's demeaning policy and work at one weighted point."""

    def __init__(
        self,
        design: FloatArray,
        grouping: Grouping,
        weights: FloatArray,
        options: AbsorbedOptions,
        warm: AbsorptionState | None = None,
        *,
        native: NativeProjection | None = None,
    ) -> None:
        if not (np.isfinite(weights).all() and (weights > 0).all()):
            raise AbsorptionFailedError(
                "the expected curvature weights are not positive"
            )
        if native is None:
            native = NativeProjection(
                grouping, tuple(f"c{j}" for j in range(design.shape[1]))
            )
        prepared = prepare_weights(grouping, weights)
        self.grouping, self.weights = prepared.grouping, prepared.weights
        self.options, self.prepared = options, prepared
        self.metric = WeightedJointMetric(native, design, prepared)
        self.demeanings = 0
        self.sweeps = 0
        self.lsmr = 0
        self.relative = INNER_FLOOR
        self.slopes_state: AbsorptionState | None = None
        self.slope_scale: FloatArray | None = None
        if design.shape[1]:
            residual, coefficients = self._demeaned(design, warm=warm)
            try:
                self.metric.bind_slopes(residual, coefficients, symmetric=True)
            except np.linalg.LinAlgError as error:
                raise AbsorptionFailedError(
                    f"the absorbed slope Gram is not positive definite: {error}"
                ) from error

    def _means(self, column: FloatArray) -> tuple[float, float]:
        """The largest absolute weighted group mean of ``column``, and of ``|column|``.

        Over every block; the second is the scale on which the means round.
        """
        signed, absolute = 0.0, 0.0
        blocks = self.grouping.blocks
        for block, total in zip(blocks, self.prepared.totals, strict=True):
            sums = np.bincount(block.codes, self.weights * column, block.n_levels)
            sizes = np.bincount(
                block.codes, self.weights * np.abs(column), block.n_levels
            )
            signed = max(signed, float(np.max(np.abs(sums / total))))
            absolute = max(absolute, float(np.max(sizes / total)))
        return signed, absolute

    def _demeaned(
        self,
        values: FloatArray,
        *,
        relative: bool = False,
        warm: AbsorptionState | None = None,
    ) -> tuple[FloatArray, list[FloatArray]]:
        """Demean the columns of ``values`` under ``W``; the residual and effects.

        The slope columns are divided by their largest absolute values and demeaned
        to the absorber's ``absorb_tol_final``, from ``warm`` where it is bound to
        the same columns.  With ``relative`` (the single column of a step, whose
        group means vanish at a root) the column is divided by its largest weighted
        group mean of absolute values, the scale on which its means round, and the
        tolerance is ``self.relative`` times its opening largest group mean, at
        least :data:`ROUNDING_MEAN` (not the absorber's final tolerance: the
        projection only preconditions the step, module docstring).
        """
        columns = values.reshape(values.shape[0], -1)
        tolerance = self.options.absorb_tol_final
        names = tuple(f"c{j}" for j in range(columns.shape[1]))
        if relative:
            fitted, coefficients = self._within(columns, self.relative)
            if fitted is not None:
                assert coefficients is not None
                self.demeanings += 1
                return columns - fitted, [np.asarray(a) for a in coefficients]
            opening, rounding = self._means(columns[:, 0])
            scale = np.array([rounding if rounding > 0 else 1.0])
            tolerance = max(ROUNDING_MEAN, self.relative * opening / scale[0])
            warm = None
        else:
            scale = np.max(np.abs(columns), axis=0)
            scale[~(scale > 0)] = 1.0
            if warm is not None and (
                warm.columns != names or warm.grouping is not self.grouping
            ):
                warm = None
        if not np.isfinite(scale).all() or not math.isfinite(tolerance):
            raise FloatingPointError("a demeaned column is not representable")
        if not relative:
            self.slope_scale = scale
        columns = columns / scale
        fitted, coefficients = (
            (None, None) if relative else self._within(columns, SLOPE_LSMR)
        )
        if fitted is not None:
            assert coefficients is not None
            self.demeanings += columns.shape[1]
            self.slopes_state = AbsorptionState(self.grouping, names, coefficients)
            residual = (columns - fitted) * scale
            return residual, [np.asarray(a) * scale for a in coefficients]
        seed = self._native_seed(columns, warm, coefficients)
        result = self._absorbed(columns, names, tolerance, seed)
        if seed is not warm and not result.converged:
            result = self._absorbed(columns, names, tolerance, warm)
        self.demeanings += columns.shape[1]
        if not result.converged:
            raise AbsorptionFailedError(
                f"the absorbed step's demeaning ended {result.status}: {result.reason}"
            )
        if not relative:
            self.slopes_state = result.state
        residual = np.asarray(result.residual) * scale
        effects = [np.asarray(a) * scale for a in result.state.coefficients]
        return residual, effects

    def _native_seed(
        self,
        columns: FloatArray,
        warm: AbsorptionState | None,
        coefficients: Coefficients | None,
    ) -> AbsorptionState | None:
        """Use a declined native slope state only after a better fresh group check."""
        if warm is None or coefficients is None:
            return warm
        try:
            offered = candidate(columns, coefficients, self.grouping)
            offered_error = fresh_check(offered, self.prepared).maximum
            del offered
            current = candidate(columns, warm.coefficients, self.grouping)
            if offered_error < fresh_check(current, self.prepared).maximum:
                return AbsorptionState(self.grouping, warm.columns, coefficients)
        except (FloatingPointError, MemoryError, ValueError):
            pass  # The optional offer does not own the original fallback.
        return warm

    def _absorbed(
        self,
        columns: FloatArray,
        names: tuple[str, ...],
        tolerance: float,
        state: AbsorptionState | None,
    ) -> AbsorptionResult:
        """Run the existing absorber and charge all of its attempted sweeps."""
        result = absorb(
            columns,
            self.prepared,
            names,
            tolerance=tolerance,
            max_sweeps=self.options.absorb_max_sweeps,
            acceleration=self.options.absorb_acceleration,
            state=state,
        )
        self.sweeps += int(result.sweeps)
        return result

    def _within(
        self, columns: FloatArray, tolerance: float
    ) -> tuple[FloatArray | None, Coefficients | None]:
        """The accepted fitted component and any finite native block coefficients.

        LSMR on the weighted normal equations of the indicators with the diagonal
        (Jacobi) preconditioner only, to the relative normal-equation residual
        ``tolerance`` (module docstring). A batch ending without convergence can
        supply a starting point for the slope fallback, never its result.
        """
        calls = self.metric.step.calls
        before = len(calls)
        found = self.metric.native_batch(columns, tolerance=tolerance)
        # Count returned solver work even when its coefficients are declined.
        if len(calls) > before:
            self.lsmr += sum(calls[before].iterations)
        if found is None:
            return None, None
        if not all(found.converged):
            return None, found.coefficients
        fitted = np.zeros_like(columns)
        for block, a in zip(self.grouping.blocks, found.coefficients, strict=True):
            fitted += a[block.codes]
        if not np.isfinite(fitted).all():
            return None, None
        return fitted, found.coefficients

    def project(self, values: FloatArray) -> JointVector:
        """``P_W(values)`` as a vector of the span (module docstring)."""
        residual, effects = self._demeaned(values, relative=True)
        return self.metric.projected_action(residual, effects)


@dataclass(frozen=True)
class StepControls:
    """What one absorbed step reads beside the rows of its state.

    ``criterion`` is the value ``L`` of the state and ``tau`` its stage power.
    With ``newton_only`` (the stages of the path in the power) a direction of
    nonpositive curvature raises :class:`IndefiniteStepError` instead of giving the
    IRLS step.  ``previous``, the record of the previous step of the solve, gives the
    first projection's forcing term and the start of the slope demeaning; ``floor``
    bounds the forcing term below (module docstring).
    """

    criterion: float
    tau: float
    newton_only: bool = False
    previous: AbsorbedStep | None = None
    floor: float = 0.0


def absorbed_step(
    design: FloatArray,
    basis: CertificateBasis,
    rows: tuple[FloatArray, FloatArray, FloatArray],
    options: AbsorbedOptions,
    controls: StepControls,
    *,
    native: NativeProjection | None = None,
) -> tuple[FloatArray, AbsorbedStep]:
    """The step ``[d_theta, d_alpha]`` of the absorbed iteration and its record.

    ``rows`` holds ``b = a r``, ``C = a c`` and ``W = a w`` of the state.
    ``native`` is the design shared by the fit's successive weighted points.
    ``AbsorptionFailedError`` where a demeaning does not converge or the absorbed
    slope Gram is not positive definite; ``FloatingPointError`` where a value is not
    representable (:class:`StepControls` for the rest).
    """
    criterion, tau, previous = controls.criterion, controls.tau, controls.previous
    newton_only, floor = controls.newton_only, controls.floor
    b, curvature, weights = rows
    warm = None if previous is None else previous.slopes
    projector = _Projector(
        design, basis.grouping, weights, options, warm, native=native
    )
    eta = MAX_FORCING if previous is None else previous.forcing
    projector.relative = max(INNER_FLOOR, INNER_FRACTION * eta)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        start = projector.project(b / weights)
    gz0 = float(np.dot(b, start.index))
    kind, cg = "irls", 0
    step = start
    if math.isfinite(gz0) and gz0 > 0:
        eta = min(MAX_FORCING, max(floor, (gz0 / max(abs(criterion), gz0)) ** 0.25))
        projector.relative = max(INNER_FLOOR, INNER_FRACTION * eta)
        x = JointVector(
            np.zeros_like(b),
            np.zeros_like(start.slopes),
            [np.zeros_like(e) for e in start.effects],
        )
        g, z, p, gz = b.copy(), start, start, gz0
        kind = "newton_limit"
        for cg in range(1, MAX_CG + 1):  # noqa: B007 -- the count is recorded
            cp = curvature * p.index
            php = float(np.dot(p.index, cp))
            if not (math.isfinite(php) and php > 0):
                kind = "irls"
                break
            alpha = gz / php
            x = x.axpy(alpha, p)
            g_old, g = g, g - alpha * cp
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                z = projector.project(g / weights)
            gz_new = float(np.dot(g, z.index))
            if not math.isfinite(gz_new):
                kind = "irls"
                break
            if gz_new <= (eta * eta) * gz0:
                kind = "newton"
                break
            # Flexible (Polak-Ribiere) update: the preconditioner varies.
            beta = max(0.0, (gz_new - float(np.dot(g_old, z.index))) / gz)
            p = z.axpy(beta, p)
            gz = gz_new
        if kind != "irls":
            step = x
        elif newton_only:
            raise IndefiniteStepError(
                "the Newton step of a path stage met nonpositive curvature after "
                f"{cg} CG iterations: the point has left the branch's neighborhood"
            )
    alpha_kept = coordinates(basis, tuple(step.effects))
    delta = np.concatenate([step.slopes, alpha_kept])
    if not np.isfinite(delta).all():
        raise FloatingPointError("the root direction is not representable")
    record = AbsorbedStep(
        tau,
        kind,
        cg,
        projector.demeanings,
        projector.sweeps,
        eta,
        projector.lsmr,
        projector.slopes_state,
        projector.slope_scale,
    )
    return delta, record
