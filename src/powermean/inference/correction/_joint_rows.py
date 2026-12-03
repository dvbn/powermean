"""Joint BBP derivative weights at an admitted uncorrected point.

The score residual is r = Z m / V(m) - m² / V(m).  The existing fresh
rows supply the weighted r and c = -dr/d(log m). Use those
same rows for (C.5) and (C.6), including the fitted-mean derivatives.
"""

from typing import NamedTuple

import numpy as np

from powermean.model.variance import FloatArray, NB2Variance, PowerVariance


class JointDerivatives(NamedTuple):
    first: FloatArray
    second: FloatArray


def joint_derivatives(
    score: FloatArray,
    curvature: FloatArray,
    log_mean: FloatArray,
    variance: PowerVariance | NB2Variance,
    *,
    cell: bool,
) -> JointDerivatives:
    """Return the row weights in the first and curvature terms of the bias.

    With u = d log V / d log m - 1 and v = 1 - u, a cell term differentiates
    its instrument and has first weight -u r.  A short group differentiates
    its whole score and has first weight -c.  Both contract the total score's
    second derivative.  For a power variance this is u v r + (u - v)c.
    For NB2 the derivative of u equals u v, leaving (u - v)c.
    """
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        if isinstance(variance, PowerVariance):
            u, v = variance.tau - 1.0, 2.0 - variance.tau
            first = -u * score if cell else -curvature
            second = (u * v) * score + (u - v) * curvature
        elif variance.kappa == 0:
            first = np.zeros_like(score) if cell else -curvature
            second = -curvature
        else:
            odds = np.log(variance.kappa) + log_mean
            second = np.tanh(0.5 * odds) * curvature
            if cell:
                # Multiply by the logistic share in logs. The share alone may
                # underflow while its product with a large score is representable.
                with np.errstate(divide="ignore"):
                    log_abs = np.log(np.abs(score)) - np.logaddexp(0.0, -odds)
                first = -np.sign(score) * np.exp(log_abs)
            else:
                first = -curvature
    return JointDerivatives(first, second)
