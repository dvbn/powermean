"""Optional serial slope block with the assembly's binary64 operation order."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np

from powermean.model.variance import FloatArray

Kernel = Callable[[FloatArray, FloatArray], FloatArray | None]


@cache
def _kernel() -> Kernel | None:
    """Resolve the optional symbol once, including for older installed wheels."""
    try:
        from powermean._native.iols._kernel_cpp import (  # type: ignore[import-not-found]  # noqa: PLC0415
            _ordered_slope,
        )
    except ImportError:
        return None
    kernel: Kernel = _ordered_slope
    return kernel


def ordered_slope_values(
    design: FloatArray, curvature: FloatArray, width: int
) -> FloatArray | None:
    """The slope columns of the Hessian, or None for the checked NumPy producer."""
    if (
        type(design) is not np.ndarray
        or type(curvature) is not np.ndarray
        or design.dtype != np.float64
        or curvature.dtype != np.float64
        or design.dtype.metadata is not None
        or curvature.dtype.metadata is not None
        or curvature.ndim != 1
        or design.shape != (curvature.size, width)
        or not 0 < width * width <= curvature.size
        or not design.flags.c_contiguous
        or not curvature.flags.c_contiguous
        or not design.flags.aligned
        or not curvature.flags.aligned
    ):
        return None
    kernel = _kernel()
    return None if kernel is None else kernel(design, curvature)
