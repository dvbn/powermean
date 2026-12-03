"""Eligibility of the actually requested coefficient standard errors at fitting."""

import numpy as np
from numpy.typing import ArrayLike


def unusable_errors(standard_errors: ArrayLike, *, undefined: bool = False) -> tuple[int, ...]:
    """Positions with unusable uncertainty, except a deliberately missing request."""
    if undefined:
        return ()
    errors = np.asarray(standard_errors)
    return tuple(map(int, np.flatnonzero(~np.isfinite(errors) | (errors < 0))))
