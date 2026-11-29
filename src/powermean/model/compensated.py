"""Compensated binary64 matrix products with per-entry rounding bounds."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from powermean.model.variance import FloatArray

_DEKKER_SPLIT = 134217729.0
_DEKKER_SAFE = 1e140
_UNIT = float(np.finfo(np.float64).eps) / 2.0


class _ArithmeticTracker(Protocol):
    n_compensated_twosum_calls: int
    n_compensated_matmul_cols: int


def _pairwise_twosum(
    values: FloatArray,
    comp: FloatArray,
    tracker: _ArithmeticTracker | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Sum rows of ``values + comp`` by tree ``TwoSum`` with rigorous error bound."""
    if tracker is not None:
        tracker.n_compensated_twosum_calls += 1
    n_rows, width = values.shape
    if width == 0:
        zeros = np.zeros(n_rows, dtype=np.float64)
        return zeros, zeros
    abs_sum = np.abs(values).sum(axis=1) * (1.0 + float(width) * _UNIT)
    s, e = values, comp
    levels = 0
    while s.shape[1] > 1:
        levels += 1
        half = s.shape[1] // 2
        left, right = s[:, :half], s[:, half : 2 * half]
        total = left + right
        virtual = total - left
        err = (left - (total - virtual)) + (right - virtual)
        e_next = err + (e[:, :half] + e[:, half : 2 * half])
        if s.shape[1] & 1:
            s = np.concatenate((total, s[:, -1:]), axis=1)
            e = np.concatenate((e_next, e[:, -1:]), axis=1)
        else:
            s, e = total, e_next
    out = s[:, 0] + e[:, 0]
    underflow = float(width) * (2.0**-1020)
    bound = (
        _UNIT * np.abs(out)
        + 4.0 * float(levels + 1) * (_UNIT * _UNIT) * abs_sum
        + underflow
    )
    return out, bound


def _accurate_matmul(
    left: FloatArray,
    right: FloatArray,
    tracker: _ArithmeticTracker | None = None,
) -> tuple[FloatArray, FloatArray] | None:
    """Evaluate ``left @ right`` via Dekker ``TwoProd`` and tree ``TwoSum``."""
    with np.errstate(all="ignore"):
        l_max = float(np.abs(left).max(initial=0.0))
        r_max = float(np.abs(right).max(initial=0.0))
    if not (np.isfinite(l_max) and np.isfinite(r_max)):
        return None
    if l_max > _DEKKER_SAFE or r_max > _DEKKER_SAFE:
        return None
    n_rows, n_cols = left.shape[0], right.shape[1]
    if tracker is not None:
        tracker.n_compensated_matmul_cols += n_cols
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    err = np.zeros((n_rows, n_cols), dtype=np.float64)
    cx = _DEKKER_SPLIT * left
    hx = cx - (cx - left)
    tx = left - hx
    for col in range(n_cols):
        vec = right[:, col]
        prod = left * vec
        cy = _DEKKER_SPLIT * vec
        hy = cy - (cy - vec)
        ty = vec - hy
        comp = ((hx * hy - prod) + hx * ty + tx * hy) + tx * ty
        out[:, col], err[:, col] = _pairwise_twosum(prod, comp, tracker)
    return out, err
