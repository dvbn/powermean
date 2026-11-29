"""One forcing history per attempt, issued only at accepted origins."""

from __future__ import annotations

import numpy as np

from powermean.model.variance import FloatArray
from powermean.solve.absorbed_rhs import FORCING_INITIAL, next_forcing


class AcceptedForcing:
    """The existing score schedule, shared without sharing its users' norms."""

    def __init__(self) -> None:
        self.issued: tuple[float, float] | None = None
        self.origin: object | None = None

    @property
    def value(self) -> float:
        """Most recently issued factor, or the original opening factor."""
        return FORCING_INITIAL if self.issued is None else self.issued[1]

    def issue(self, origin: object, gradient: FloatArray) -> float:
        """Issue once per origin; a failed selection does not commit history."""
        if self.origin is not origin:
            score = float(np.max(np.abs(gradient)))
            eta = FORCING_INITIAL
            if self.issued is not None:
                eta = next_forcing(self.issued, score)
            self.issued, self.origin = (score, eta), origin
        return self.value
