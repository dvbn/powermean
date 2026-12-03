"""Fit-owned native projection structure and honest LSMR call records for R35.

The grouping/design is invariant over a fit. Each weighted outer step creates one
fresh Solver, shared by its slope batch and working RHS. LSMR iterations are kept
as LSMR iterations; they are not reported as the absorber's block sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import within

from powermean.fe.absorb import AbsorptionState
from powermean.fe.absorb_numeric import Coefficients, candidate, checked_sum
from powermean.fe.groups import Grouping
from powermean.fe.reductions import immutable_array
from powermean.model.variance import FloatArray

_NATIVE_ERRORS = (FloatingPointError, RuntimeError, ValueError, TypeError, MemoryError)
_METADATA_ERRORS = (AttributeError, *_NATIVE_ERRORS)


@dataclass(frozen=True)
class NativeCall:
    """One actual native response solve, without inferred operator/sweep counts."""

    role: str
    tolerance: float
    limit: int | None
    iterations: tuple[int, ...]
    converged: tuple[bool, ...]
    failure: str = ""


@dataclass(frozen=True)
class NativeWork:
    """Attempted setups/calls, escalation when known, and a declined offer's reason."""

    setups: int
    calls: tuple[NativeCall, ...]
    escalated: bool | None
    refusal: str = ""
    diagnostic_failure: str = ""


@dataclass(frozen=True)
class NativeBatch:
    """Original block coefficients and actual native convergence/work flags."""

    coefficients: Coefficients
    iterations: tuple[int, ...]
    converged: tuple[bool, ...]


class NativeStep:
    """One weighted step, with one lazy native setup and its actual call list."""

    def __init__(self, projection: NativeProjection, weights: FloatArray) -> None:
        """Keep the current weights; no numerical state crosses this step."""
        self.projection, self.weights = projection, weights
        self.calls: list[NativeCall] = []
        self._solver: within.Solver | None = None
        self._attempted = False
        self.refusal = ""

    def solver(self) -> within.Solver | None:
        """Make at most one setup attempt shared by slope and RHS projections."""
        if not self._attempted:
            self._attempted = True
            try:
                self._solver = self.projection.solver(self.weights)
            except _NATIVE_ERRORS as error:
                self.refusal = f"native setup declined: {error}"
        return self._solver

    def work(self, refusal: str = "") -> NativeWork:
        """Optional diagnostic metadata never decides a solution's validity."""
        escalated = None
        failure = ""
        if self._solver is not None:
            try:
                escalated = bool(self._solver.has_escalated)
            except _METADATA_ERRORS as error:
                failure = str(error)
        reason = "; ".join(filter(None, (self.refusal, refusal)))
        return NativeWork(
            int(self._attempted), tuple(self.calls), escalated, reason, failure
        )


def _coefficients(
    result: within.SolveResult | within.BatchSolveResult,
    grouping: Grouping,
    width: int,
) -> Coefficients:
    """Read checked native coefficients in the original block/level order."""
    raw = np.asarray(result.x, dtype=np.float64)
    values = raw[:, None] if raw.ndim == 1 else raw
    if values.ndim != 2 or values.shape[1] != width or not np.isfinite(values).all():
        raise FloatingPointError("native projection coefficients are not finite")
    layout, found = result.layout, []
    for slot, block in enumerate(grouping.blocks):
        count = block.n_levels
        if layout.n_levels(slot) != count:
            raise FloatingPointError("native projection changed a level count")
        first = layout.index(slot, 0, 0)
        if layout.index(slot, count - 1, 0) != first + count - 1:
            raise FloatingPointError("native projection changed level ordering")
        if not 0 <= first < first + count <= values.shape[0]:
            raise FloatingPointError("native projection coefficient bounds differ")
        found.append(immutable_array(values[first : first + count]))
    return tuple(found)


def _seed(
    grouping: Grouping, columns: tuple[str, ...], state: AbsorptionState | None
) -> Coefficients | None:
    """Only the accepted origin's actual grouping and ordered-column seed."""
    if state is None:
        return None
    if (
        type(state) is not AbsorptionState
        or state.grouping is not grouping
        or state.columns != columns
        or len(state.coefficients) != len(grouping.blocks)
    ):
        raise ValueError("native projection seed belongs to another grouping/columns")
    for block, row in zip(grouping.blocks, state.coefficients, strict=True):
        if row.shape != (block.n_levels, len(columns)) or not np.isfinite(row).all():
            raise ValueError("native projection seed coefficients are malformed")
    return state.coefficients


class NativeProjection:
    """One fit's design; diagonal preconditioning cannot escalate to an FE factor."""

    def __init__(self, grouping: Grouping, columns: tuple[str, ...]) -> None:
        """Bind a validated immutable grouping; allocate native structure lazily."""
        self.grouping, self.columns = grouping, columns
        self._design: within.Design | None = None
        # A declined tighter first offer retires it for this projection.
        self.tight_slopes_first = True

    def solver(self, weights: FloatArray) -> within.Solver:
        """Refresh only weights/preconditioning; prepare the group layout once."""
        if self._design is None:
            maximum = np.iinfo(np.uint32).max
            codes = np.empty(
                (self.grouping.n_rows, len(self.grouping.blocks)),
                dtype=np.uint32,
                order="F",
            )
            for slot, block in enumerate(self.grouping.blocks):
                if block.n_levels - 1 > maximum or (block.codes < 0).any():
                    raise ValueError("native projection codes exceed uint32")
                codes[:, slot] = block.codes
            self._design = within.Design(codes)
        return within.Solver(
            self._design, weights, within.PreconditionerConfig.Diagonal()
        )

    def slopes(
        self,
        solver: within.Solver,
        values: FloatArray,
        state: AbsorptionState | None,
        *,
        tolerance: float,
        limit: int,
        calls: list[NativeCall],
    ) -> AbsorptionState:
        """Offer a composed warm state; the original absorber checks it afresh."""
        coefficients = _seed(self.grouping, self.columns, state)
        residual = (
            values
            if coefficients is None
            else candidate(values, coefficients, self.grouping)
        )
        result = self.batch(
            solver,
            residual,
            tolerance=tolerance,
            limit=limit,
            calls=calls,
            role="slopes",
        )
        correction = result.coefficients
        if coefficients is not None:
            correction = tuple(
                checked_sum(old, new, "native projection warm coefficients")
                for old, new in zip(coefficients, correction, strict=True)
            )
        return AbsorptionState(self.grouping, self.columns, correction)

    def batch(
        self,
        solver: within.Solver,
        values: FloatArray,
        *,
        tolerance: float,
        limit: int | None,
        calls: list[NativeCall],
        role: str,
    ) -> NativeBatch:
        """Decode one batch on an existing solver without replacing its verdict.

        A None limit preserves the native library's existing default; an explicit
        caller limit is passed unchanged. Callers decide whether native flags or
        independently checked original equations admit the returned coefficients.
        """
        columns = np.asfortranarray(values, dtype=np.float64)
        options = (
            within.LsmrOptions(tol=tolerance)
            if limit is None
            else within.LsmrOptions(tol=tolerance, maxiter=limit)
        )
        slot = len(calls)
        calls.append(NativeCall(role, tolerance, limit, (), (), "call did not return"))
        result = solver.solve_batch(columns, options)
        iterations, converged = tuple(result.iterations), tuple(result.converged)
        calls[slot] = NativeCall(role, tolerance, limit, iterations, converged)
        return NativeBatch(
            _coefficients(result, self.grouping, columns.shape[1]),
            iterations,
            converged,
        )

    def rhs(
        self,
        solver: within.Solver,
        values: FloatArray,
        *,
        tolerance: float,
        limit: int,
        calls: list[NativeCall],
    ) -> Coefficients:
        """Lift RHS coefficients directly, avoiding subtraction of near equals."""
        options = within.LsmrOptions(tol=tolerance, maxiter=limit)
        slot = len(calls)
        calls.append(NativeCall("rhs", tolerance, limit, (), (), "call did not return"))
        result = solver.solve(values, options)
        calls[slot] = NativeCall(
            "rhs", tolerance, limit, (result.iterations,), (result.converged,)
        )
        return _coefficients(result, self.grouping, 1)
