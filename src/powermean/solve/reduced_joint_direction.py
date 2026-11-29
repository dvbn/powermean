"""Bounded full-joint Newton direction in the admitted FE gauge."""

from __future__ import annotations

from importlib import import_module
from typing import Protocol, cast

import numpy as np

from powermean.fe.absorb_numeric import checked_product, checked_quotient
from powermean.fe.certificate_basis import CertificateBasis, embed, lift
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_block import _Csc, _product
from powermean.solve.absorbed_certificate_factor import index_width, linalg, sparse
from powermean.solve.absorbed_certificate_geometry import moment
from powermean.solve.absorbed_dense_factor import (
    DENSE_WORKSPACE_BYTES,
    schur_workspace_bytes,
)
from powermean.solve.compact_matrix import CompactMatrix, CscStorage


class _CG(Protocol):
    def __call__(
        self, operator: object, right: FloatArray, /, *, rtol: float, maxiter: int
    ) -> tuple[FloatArray, int]: ...


_cg = cast("_CG", import_module("scipy.sparse.linalg").cg)
_EPS = float(np.finfo(np.float64).eps)
# Bound the extra work before returning to the direct path.
_MAX_ITERATIONS = 128


def safe_curvature_range(weights: FloatArray, *, minimum: float | None = None) -> bool:
    """The existing iterative offer's positive-weight range safeguard.

    This declares only that the iterative realization is out of its supported
    range. The caller retains the original equation and direct range handling.
    """
    if minimum is None:
        minimum = float(np.min(weights))
    if minimum == 0:
        positive = weights > 0
        minimum = float(np.min(weights, where=positive, initial=np.inf))
    limits = np.finfo(np.float64)
    return minimum >= max(float(limits.tiny), float(limits.eps * np.max(weights)))


def _expensive_schur(raw: CompactMatrix, n_slopes: int) -> bool:
    """Require the second FE block itself to exceed the compact entry budget."""
    parts = raw.raw
    remaining: int = parts.remainder.shape[0]
    entries: int = parts.nnz
    return (remaining - n_slopes) ** 2 > entries and schur_workspace_bytes(
        parts.dimension,
        remaining,
        entries,
        parts.left.nnz + parts.right.nnz,
        compact=True,
    ) > DENSE_WORKSPACE_BYTES


def _jacobi(raw: CompactMatrix) -> FloatArray:
    """Read square roots of the checked joint diagonal in implicit coordinates."""
    parts = raw.raw
    tail = parts.remainder.matrix
    matrix = sparse.csc_array((tail.data, tail.indices, tail.indptr), shape=tail.shape)
    diagonal = np.empty(parts.dimension)
    start, stop = parts.block
    diagonal[start:stop] = parts.diagonal.view()
    diagonal[parts.remaining.view()] = matrix.diagonal()
    if not np.isfinite(diagonal).all() or (diagonal < np.finfo(np.float64).tiny).any():
        raise FloatingPointError("the joint Jacobi scale is outside the normal range")
    return np.sqrt(diagonal)


def _row_coordinates(
    basis: CertificateBasis, n_slopes: int, size: int
) -> tuple[IndexArray, IndexArray]:
    """Map the two blocks to their canonical coordinates, with a zero reference."""
    rows: list[IndexArray] = []
    for block, positions in zip(basis.grouping.blocks, basis.positions, strict=True):
        kept = positions[block.codes]
        rows.append(np.where(kept >= 0, n_slopes + kept, size))
    first, second = rows
    return first, second


def _operator(
    design: FloatArray,
    basis: CertificateBasis,
    curvature: FloatArray,
    scale: FloatArray,
) -> object:
    """Apply R'R, for R = sqrt(C) B diag(scale)^-1, by row gathers and sums."""
    size, k = scale.size, design.shape[1]
    first, second = _row_coordinates(basis, k, size)
    root = np.sqrt(curvature)
    padded: FloatArray = np.append(scale, 1.0)
    first_scale = checked_quotient(root, padded[first])
    second_scale = checked_quotient(root, padded[second])
    slopes = checked_quotient(checked_product(root[:, None], design), scale[:k])

    def matvec(values: FloatArray) -> FloatArray:
        coefficients: FloatArray = np.append(values, 0.0)
        q = slopes @ coefficients[:k]
        q += first_scale * coefficients[first] + second_scale * coefficients[second]
        found = np.bincount(first, first_scale * q, minlength=size + 1)
        found += np.bincount(second, second_scale * q, minlength=size + 1)
        found[:k] = slopes.T @ q
        if not np.isfinite(found).all():
            raise FloatingPointError("the joint matrix action is not finite")
        return found[:size]

    return linalg.LinearOperator((size, size), matvec=matvec, dtype=np.float64)


def _schur_step(
    raw: CompactMatrix, scaled_right: FloatArray, scale: FloatArray, peak: float,
) -> FloatArray | None:
    """Apply the implicit Schur complement without storing its fill."""
    parts = raw.raw
    head = slice(*parts.block)
    tail = parts.remaining.view()
    head_scale, tail_scale = scale[head], scale[tail]
    unit_diagonal = (parts.diagonal.view() / head_scale) / head_scale

    def matrix(storage: CscStorage) -> _Csc:
        stored = storage.matrix
        return cast("_Csc", sparse.csc_array(
            (stored.data, stored.indices, stored.indptr), shape=stored.shape
        ))

    left, right, rest = map(matrix, (parts.left, parts.right, parts.remainder))
    normalized = scaled_right / peak
    head_action = (normalized[head] / unit_diagonal) / head_scale
    reduced = normalized[tail] - _product(left, head_action) / tail_scale

    def multiply(value: FloatArray) -> FloatArray:
        z = value / tail_scale
        head_effect = _product(right, z) / head_scale
        action = (head_effect / unit_diagonal) / head_scale
        return (_product(rest, z) - _product(left, action)) / tail_scale

    size = tail.size
    operator = linalg.LinearOperator((size, size), matvec=multiply, dtype=np.float64)
    values, status = _cg(
        operator, reduced, rtol=32 * _EPS, maxiter=_MAX_ITERATIONS
    )
    if status or not np.isfinite(values).all():
        return None
    step = np.empty_like(scale)
    step[tail] = values / tail_scale
    head_effect = _product(right, step[tail]) / head_scale
    step[head] = ((normalized[head] - head_effect) / unit_diagonal) / head_scale
    return step * peak


def iterated_direction(
    design: FloatArray,
    basis: CertificateBasis,
    raw: CompactMatrix,
    curvature: FloatArray,
    score: FloatArray,
    *,
    tolerance: float,
) -> tuple[FloatArray, FloatArray] | None:
    """Try bounded CG and recompute every kept equation from the returned row step."""
    k = design.shape[1]
    if not _expensive_schur(raw, k) or index_width(raw.shape[0], raw.nnz):
        return None
    scale = _jacobi(raw)
    sums = moment(design, score, basis)
    right = checked_quotient(sums, scale)
    peak = float(np.max(np.abs(right)))
    if not peak:
        return None
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        if np.any(curvature == 0):
            step = _schur_step(raw, right, scale, peak)
            if step is None:
                return None
        else:
            operator = _operator(design, basis, curvature, scale)
            values, status = _cg(
                operator, right / peak, rtol=32 * _EPS, maxiter=_MAX_ITERATIONS
            )
            if status or not np.isfinite(values).all():
                return None
            step = values * peak / scale
        change = design @ step[:k] + lift(basis, embed(basis, step[k:]))
    if not np.isfinite(step).all() or not np.isfinite(change).all():
        return None
    # Use checked original row products and sums, independent of the CG matvec and
    # its recurrence. Scale only after reducing the signed score and fitted action.
    achieved = moment(design, checked_product(curvature, change), basis)
    error = checked_quotient(achieved, scale) - right
    if float(np.max(np.abs(error))) > min(tolerance, 512 * _EPS) * peak:
        return None
    return step, change
