"""Native convergence and fresh equation checks, separate from certification.

The caller supplies the native rule's verdict and the original equation's own
units and bound. This record supplies no universal score tolerance, root search,
certificate geometry or fallback to full certification (owner's R111/R112).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Certification = Literal["convergence", "full"]
CERTIFICATIONS: tuple[Certification, ...] = ("convergence", "full")
CONVERGED_MESSAGE = (
    "Solver convergence rule met; original equations re-evaluated; "
    "full certification not requested"
)


@dataclass(frozen=True)
class EquationCheck:
    """An actually evaluated residual, with its existing bound or finite-only rule.

    ``bound=None`` means that this equation has no applicable scalar stopping
    bound. It records a finite residual; it does not claim a zero or a passed
    full-certificate gate. Unperformed equations have no record.
    """

    name: str
    residual: float
    units: str
    bound: float | None
    reason: str = ""

    def __post_init__(self) -> None:
        """Require an identified equation and a meaningful stated bound."""
        if not self.name or not self.units:
            raise ValueError("a fresh equation check names its equation and units")
        if self.bound is not None and (
            not math.isfinite(self.bound) or self.bound < 0
        ):
            raise ValueError("an equation bound must be finite and nonnegative")

    @property
    def passed(self) -> bool:
        """Whether the fresh residual is finite and meets its applicable bound."""
        return (
            math.isfinite(self.residual)
            and self.residual >= 0
            and (self.bound is None or self.residual <= self.bound)
        )

    @property
    def failure(self) -> str | None:
        """Name the failed equation, units and bound without relabelling success."""
        if self.passed:
            return None
        bound = "finite nonnegative residual" if self.bound is None else repr(self.bound)
        detail = (
            f"fresh equation {self.name}: residual={self.residual!r}; "
            f"units={self.units}; bound={bound}"
        )
        return detail if not self.reason else f"{detail}; {self.reason}"


@dataclass(frozen=True)
class ConvergenceCheck:
    """Native solve evidence plus the performed same-point equation checks.

    A solver-specific reader decides ``native_converged`` from actual history.
    In particular, a generic alias such as ``no_progress`` is not a native rule.
    A failed required replay never triggers an implicit certificate or retry.
    """

    native_reason: str
    native_converged: bool
    equations: tuple[EquationCheck, ...]

    @property
    def accepted(self) -> bool:
        """Whether the native rule and all required fresh checks succeeded."""
        return (
            self.native_converged
            and bool(self.equations)
            and all(check.passed for check in self.equations)
        )

    @property
    def status(self) -> str:
        """The public convergence status, or the actual failed boundary."""
        if not self.native_converged:
            return self.native_reason
        return "converged" if self.accepted else "equation_check_failed"

    @property
    def message(self) -> str:
        """Success wording, or the named first failed replay."""
        if not self.native_converged:
            return f"Solver convergence rule not met: {self.native_reason}"
        if not self.equations:
            return "Original equations were not re-evaluated"
        return next(
            (failure for check in self.equations if (failure := check.failure) is not None),
            (
                CONVERGED_MESSAGE.replace("full certification", "one more Newton step checked; full certification")
                if any(check.name == "one more Newton step" for check in self.equations)
                else CONVERGED_MESSAGE
            ),
        )
