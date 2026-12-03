"""Native stopping evidence and fresh original moments on the cancelled chart."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.admission_records import WorkLog
from powermean.model.variance import CancelledFamily, FloatArray, cancelled_score_unit
from powermean.solve.convergence import ConvergenceCheck, EquationCheck
from powermean.solve.newton_trace import NativeReason
from powermean.solve.status import NATIVE_STATUS, Status
from powermean.systems.admitted import CapturedFit
from powermean.systems.identified import IdentifiedState

if TYPE_CHECKING:
    from powermean.solve.cancelled_newton_check import CancelledNewtonCheck


@dataclass(frozen=True)
class ReplayedCancelledPoint:
    """Actual retained point, fresh equation state and immutable replay evidence."""

    _point: FloatStorage
    variance: CancelledFamily
    state: IdentifiedState | None
    convergence: ConvergenceCheck
    native: NativeReason
    error: str = ""
    newton: CancelledNewtonCheck | None = None

    @property
    def point(self) -> FloatArray:
        """Identified coefficients of this attempt."""
        return self._point.view()

    @property
    def accepted(self) -> bool:
        """Whether the native stop and the performed original checks passed."""
        return self.convergence.accepted

    @property
    def status(self) -> Status:
        """Keep an operative failure separate from a failed mandatory replay."""
        if not self.convergence.native_converged:
            return NATIVE_STATUS[self.native]
        return "converged" if self.accepted else "equation_check_failed"


def replay(  # noqa: PLR0913 -- actual native reason, replay and run context
    capture: CapturedFit,
    theta: FloatArray,
    variance: CancelledFamily,
    native: NativeReason,
    *,
    equation: Literal["gamma", "bridge", "root"],
    gradient_tol: float,
    work: WorkLog,
    reason: str | None = None,
    bridge_checks: tuple[EquationCheck, ...] = (),
) -> ReplayedCancelledPoint:
    """Evaluate the returned point afresh using its actual solver's units."""
    name = "cancelled identified score"
    units = "identified sum moment"
    bound: float | None = None
    if equation != "bridge":
        bound = gradient_tol * cancelled_score_unit(capture.z, capture.obs_weights)
    if equation == "gamma":
        units = "identified criterion gradient per physical row"
    point = FloatStorage.store(theta)
    accepted = native == "native_stop"
    error = ""
    state = None
    maximum = float("nan")
    try:
        state = work.run(
            "fresh_equations",
            lambda: capture.equations(point.view(), variance=variance),
        )
        score = state.score
        if equation == "gamma":
            score = -score / capture.admission.geometry.structure.n_rows
        maximum = float(np.max(np.abs(score), initial=0.0))
    except (FloatingPointError, ValueError) as exc:
        error = str(exc)
    checks = (*bridge_checks, EquationCheck(name, maximum, units, bound, error))
    convergence = ConvergenceCheck(reason or native, accepted, checks)
    return ReplayedCancelledPoint(point, variance, state, convergence, native, error)
