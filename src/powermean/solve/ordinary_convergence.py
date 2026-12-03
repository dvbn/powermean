"""Fresh no-effect estimating equations in the coordinates of each native solver."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from powermean.model.variance import FloatArray, score_unit
from powermean.solve.convergence import ConvergenceCheck, EquationCheck
from powermean.solve.newton_trace import NativeReason
from powermean.solve.options import SolverOptions
from powermean.solve.status import NATIVE_STATUS, Status
from powermean.systems.joint import JointReplay, JointSystem

NonlinearRule = Literal["convex", "root", "iols"]


def joint_check(
    system: JointSystem,
    score: FloatArray | None,
    options: SolverOptions,
    reason: NativeReason,
    rule: NonlinearRule,
) -> ConvergenceCheck:
    """Check the observed sum, averaging only for the convex Newton provider.

    The optional iOLS solver has a fixed-point stop with native map checks.
    Its reported slope and intercept score diagnostics impose no admission bound.
    """
    if rule == "root":
        name, units = "joint exterior score", "sum in scaled design coordinates"
    else:
        name = "joint score" if rule == "convex" else "iOLS original moments"
        units = "weighted average in scaled design coordinates"
    residual = math.inf
    if score is not None:
        residual = float(np.max(np.abs(score), initial=0.0))
    bound = None
    if rule != "iols":
        unit = score_unit(system.active_z, system.active_weights, system.variance)
        bound = min(options.gradient_tol * unit, float(np.finfo(float).max))
    equation = EquationCheck(name, residual, units, bound)
    return ConvergenceCheck(reason, reason == "native_stop", (equation,))


def nonlinear_status(check: ConvergenceCheck, reason: NativeReason) -> Status:
    """Native limits retain their public status even when the point is a root."""
    if not check.native_converged:
        return NATIVE_STATUS[reason]
    return "converged" if check.accepted else "equation_check_failed"


@dataclass(frozen=True, eq=False)
class StagePoint:
    """The point to continue from and the actual checks of that stage."""
    gamma: FloatArray
    check: ConvergenceCheck
    evaluation: JointReplay | None = None

    @property
    def accepted(self) -> bool:
        return self.check.accepted
