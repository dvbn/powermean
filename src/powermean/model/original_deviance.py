"""Convex row losses measured from the saturated mean on positive outcomes."""

from __future__ import annotations

import numpy as np

from powermean.model.rows import _exp_tail_factor, _log_sum
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance, _finite_result, _mean


def _quadratic(log_scale: FloatArray, step: FloatArray, factor: FloatArray) -> FloatArray:
    """Form scale times step squared over two in a safe multiplication order."""
    half_scale = 0.5 * np.exp(log_scale)
    value = (half_scale * step) * step * factor
    normal = np.finfo(float).tiny
    indirect = (step != 0.0) & (
        (half_scale < normal) | (value < normal) | ~np.isfinite(value)
    )
    ds, f = step[indirect], factor[indirect]
    value[indirect] = np.exp(log_scale[indirect] + 2*np.log(np.abs(ds)) + np.log(0.5*f))
    return value


def _power_tail(log_scale: FloatArray, step: FloatArray, rate: float) -> FloatArray | float:
    """The scaled exponential remainder divided by its nonzero rate."""
    if rate == 0.0:
        return 0.0
    argument = rate * step
    close = np.abs(argument) <= 0.5
    value = np.empty_like(step)
    log_rate = np.log(abs(rate))
    value[close] = _quadratic(
        log_scale[close] + log_rate, step[close], _exp_tail_factor(-argument[close]),
    )
    a = argument[~close]
    log_tail = a.copy()
    moderate = a < 48.0
    log_tail[moderate] = np.log(np.expm1(a[moderate]) - a[moderate])
    value[~close] = np.exp(log_scale[~close] + log_tail - log_rate)
    return np.copysign(value, rate)


def _log_remainder(x: FloatArray) -> FloatArray:
    """Return (log1p(x) - x) / x**2, including its limit at zero."""
    value = np.empty_like(x)
    close = np.abs(x) < 2.0**-10
    a = x[close]
    value[close] = -0.5 + a*(1/3 + a*(-1/4 + a*(1/5 + a*(-1/6 + a/7))))
    b = x[~close]
    value[~close] = (np.log1p(b) - b) / (b*b)
    return value


def _nb2_deviance(
    log_z: FloatArray, gap: FloatArray, kappa: float, log_weight: FloatArray | float,
) -> FloatArray:
    """Subtract the NB2 loss at the outcome without subtracting rounded losses.

    The smaller logistic share p at the saturated mean lets us write the
    Bregman remainder as min(z, 1/kappa) * [log1p(p*expm1(t))/p - t].
    The complement identity reverses t when kappa*z exceeds one.
    """
    log_kappa = np.log(kappa)
    odds = log_kappa + log_z
    log_scale = np.minimum(log_z, -log_kappa) + log_weight
    log_share = -np.logaddexp(0.0, np.abs(odds))
    step = np.where(odds > 0.0, gap, -gap)
    value = np.empty_like(step)

    close = np.abs(step) <= 0.5
    t = step[close]
    share = np.exp(log_share[close])
    tail = np.expm1(t)
    exprel = np.divide(tail, t, out=np.ones_like(t), where=t != 0.0)
    factor = _exp_tail_factor(-t) + 2*share*exprel**2*_log_remainder(share*tail)
    value[close] = _quadratic(log_scale[close], t, factor)

    negative = step < -0.5
    t = step[negative]
    tail = np.expm1(t)
    argument = np.exp(log_share[negative]) * tail
    ratio = np.divide(np.log1p(argument), argument, out=np.ones_like(t), where=argument != 0.0)
    tail = tail*ratio - t
    scale = np.exp(log_scale[negative])
    scaled = scale * tail
    indirect = (scale < np.finfo(float).tiny) | ~np.isfinite(scaled)
    scaled[indirect] = np.exp(log_scale[negative][indirect] + np.log(tail[indirect]))
    value[negative] = scaled

    positive = step > 0.5
    t = step[positive]
    log_p = log_share[positive]
    log_ratio = t + np.log(-np.expm1(-t))
    log_argument = log_p + log_ratio
    resolved = log_argument >= -40.0
    log_ratio[resolved] = np.log(np.logaddexp(0.0, log_argument[resolved])) - log_p[resolved]
    log_weight = log_scale[positive]
    one = np.ones_like(t)
    value[positive] = _log_sum(log_weight + log_ratio, one, log_weight + np.log(t), -one)
    return value


def original_deviance(
    z: FloatArray, log_z: FloatArray, gap: FloatArray, mean: FloatArray,
    variance: PowerVariance | NB2Variance, *, log_weight: FloatArray | None = None,
) -> FloatArray:
    """Evaluate the same convex criterion up to an outcome-only constant."""
    scale = 0.0 if log_weight is None else log_weight
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if isinstance(variance, NB2Variance) and variance.kappa > 0.0:
            value = _nb2_deviance(log_z, gap, variance.kappa, scale)
        elif isinstance(variance, PowerVariance) and variance.tau != 1.0:
            log_scale = (2 - variance.tau) * log_z + scale
            value = (
                _power_tail(log_scale, -gap, 2 - variance.tau)
                - _power_tail(log_scale, -gap, 1 - variance.tau)
            )
        elif log_weight is not None:
            value = _power_tail(log_z + log_weight, -gap, 1.)
        else:
            value = np.empty_like(gap)
            close = np.abs(gap) <= 0.5
            t = gap[close]
            value[close] = (0.5 * z[close] * t) * t * _exp_tail_factor(t)
            above, below = gap > 0.5, gap < -0.5
            value[above] = z[above] * (np.expm1(-gap[above]) + gap[above])
            value[below] = (mean[below] - z[below]) + z[below] * gap[below]
    return _finite_result(value, "deviance")


def average_original_deviance(
    z: FloatArray, log_z: FloatArray, gap: FloatArray, mean: FloatArray,
    variance: PowerVariance | NB2Variance, weights: FloatArray,
) -> np.float64:
    """Average row losses, combining weights before a range-limited row rounds."""
    try:
        value = _mean(original_deviance(z, log_z, gap, mean, variance), weights)
    except FloatingPointError:
        value = np.nan
    if not np.isfinite(value):
        largest = np.max(weights)
        with np.errstate(over="ignore", under="ignore"):
            log_mass = np.log(largest) + np.log(np.sum(weights/largest))
            weighted = original_deviance(
                z, log_z, gap, mean, variance, log_weight=np.log(weights) - log_mass,
            )
            value = np.sum(weighted)
    if not np.isfinite(value):
        raise FloatingPointError("average deviance is not representable")
    return np.float64(value)
