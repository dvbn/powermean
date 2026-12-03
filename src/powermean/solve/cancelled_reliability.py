"""Local SE precision estimate for a cancelled root recovered by continuation.

This is a numerical warning diagnostic, never a certificate gate. It uses the
already evaluated final equations and same-target certificates, with no new
equation evaluation or factorization. It is a local sensitivity estimate, not a
rigorous error bound: rounding in a nonlinear moment need not behave like an
arbitrary perturbation of its sum.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from powermean.model.variance import FloatArray
from powermean.solve.cancelled_certificate import CertifiedCancelledPoint
from powermean.solve.cancelled_records import CancelledCertificate
from powermean.solve.quantities import euclidean_norm
from powermean.systems.identified import IdentifiedState


def relative_se_uncertainty(
    final: CertifiedCancelledPoint, history: Sequence[CancelledCertificate]
) -> float | None:
    """The local estimate, or unavailable when its diagnostic cannot be formed.

    A diagnostic outside binary64 range must not refuse an accepted fit, nor
    produce incidental floating-point warnings in place of the SE warning.
    """
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            return _estimate(final, history)
        except (FloatingPointError, ValueError, OverflowError, ZeroDivisionError):
            return None


def _estimate(
    final: CertifiedCancelledPoint, history: Sequence[CancelledCertificate]
) -> float | None:
    """Estimate relative SE uncertainty from local SE changes and moment rounding.

    Write H = D A D, using the certificate LU's diagonal equilibration. In D theta
    coordinates the Newton correction gives the observed root error. A binary64
    rounding proxy for the moment uses the norms of its two row contributions
    (t and t-rho) times each design column's norm. LAPACK's existing rcond of A
    estimates its amplification by A^-1. The sum of the observed correction and
    this roundoff proxy is mapped to relative SE error by the largest secant
    sensitivity among the four nearest distinct same-target certificates whose
    SEs remain within a factor of two. Distant iterates near another singularity
    do not describe local sensitivity at this point.

    No SE is floored, covariance changed, or result refused. Missing finite
    quantities or a missing secant mean that no estimate is available.
    """
    certificate, state = final.certificate, final.state
    check = certificate.measures.coefficients
    hessian, correction = certificate.hessian, certificate.correction
    if state is None or check is None or hessian is None or correction is None:
        return None
    neighbors = (
        (prior.gamma, prior.measures.coefficients.standard_errors)
        for prior in reversed(history)
        if prior.variance == certificate.variance
        and prior.measures.coefficients is not None
    )
    return point_uncertainty(
        state,
        hessian,
        correction,
        certificate.measures.rcond,
        check.standard_errors,
        neighbors=neighbors,
    )


def point_uncertainty(
    state: IdentifiedState,
    hessian: FloatArray,
    correction: FloatArray,
    rcond: float,
    errors: FloatArray,
    *,
    neighbors: Iterable[tuple[FloatArray, FloatArray]]
    | Callable[[FloatArray], Iterable[tuple[FloatArray, FloatArray]]],
) -> float | None:
    """Apply the existing same-family secant estimate to genuine evaluated points."""
    if not np.isfinite(errors).all() or np.any(errors <= 0):
        return None
    if not math.isfinite(rcond) or rcond <= 0:
        return None
    magnitude = np.abs(hessian)
    scale = np.sqrt(np.maximum(magnitude.max(axis=0), magnitude.max(axis=1)))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        return None
    equilibrated_norm = float(np.linalg.norm(hessian / scale[:, None] / scale, 1))
    row_scale = euclidean_norm(state.full_state.t)
    row_scale += euclidean_norm(state.full_state.t - state.full_state.rho)
    column_norms = np.sqrt(np.diag(state.design.identified_gram))
    roundoff = np.finfo(np.float64).eps / 2 * row_scale * column_norms
    uncertainty = float(np.linalg.norm(scale * correction, 1))
    uncertainty += float(np.sum(roundoff / scale)) / (rcond * equilibrated_norm)
    if not math.isfinite(uncertainty):
        return None
    sensitivity = (
        _se_sensitivity(
            state.theta, neighbors(scale), scale, errors, nearest_first=True
        )
        if callable(neighbors)
        else _se_sensitivity(state.theta, neighbors, scale, errors)
    )
    if sensitivity is None:
        return None
    estimate = sensitivity * uncertainty
    return estimate if math.isfinite(estimate) else None


def _se_sensitivity(
    current: FloatArray,
    observations: Iterable[tuple[FloatArray, FloatArray]],
    scale: FloatArray,
    errors: FloatArray,
    *,
    nearest_first: bool = False,
) -> float | None:
    """The largest local secant from the four nearest distinct target points."""
    neighbors: list[tuple[float, float]] = []
    seen: set[bytes] = set()
    for point, old_errors in observations:
        if point.shape != current.shape:
            continue
        identity = point.tobytes()
        if identity in seen:
            continue
        seen.add(identity)
        distance = float(np.linalg.norm(scale * (point - current), 1))
        if distance == 0 or old_errors.shape != errors.shape:
            continue
        if not np.isfinite(old_errors).all() or np.any(
            (old_errors < errors / 2) | (old_errors > errors * 2)
        ):
            continue
        change = float(np.max(np.abs(old_errors - errors) / errors))
        if math.isfinite(distance) and math.isfinite(change):
            neighbors.append((distance, change / distance))
            if nearest_first and len(neighbors) == 4:
                break
    if not neighbors:
        return None
    neighbors.sort(key=lambda item: item[0])
    return max(item[1] for item in neighbors[:4])
