"""Full-chart BBP contractions for partitioned joint sampling units.

For cells, the partition supplies disjoint dependency cliques. For short
histories, it supplies independent groups. Their score meats coincide on
the same partition, while the first-term row derivatives can differ.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from powermean.fe._cancel_storage import IndexArray
from powermean.inference.correction._joint_rows import JointDerivatives
from powermean.inference.correction.grouped_pairs import GroupedCellPairs
from powermean.inference.correction.short_group import _exact_symmetric
from powermean.model.variance import FloatArray

_GROUPS_PER_SOLVE = 32
_PAIR_TILE_ENTRIES = 65536


class JointContractions(NamedTuple):
    first: FloatArray
    second: FloatArray
    inner_covariance: FloatArray


def _row_quadratic(design: csr_matrix, covariance: FloatArray) -> FloatArray:
    """Evaluate the row quadratic forms in bounded tiles of nonzeros."""
    n = design.shape[0]
    counts = np.diff(design.indptr)
    width = int(counts.max(initial=0))
    result = np.zeros(n, dtype=np.float64)
    if not width:
        return result
    tile = max(1, _PAIR_TILE_ENTRIES // (width * width))
    columns = np.arange(width)
    for start in range(0, n, tile):
        end = min(n, start + tile)
        present = columns < counts[start:end, None]
        spans = design.indptr[start:end, None] + columns
        indices = np.zeros(present.shape, dtype=np.intp)
        values = np.zeros(present.shape, dtype=np.float64)
        indices[present] = design.indices[spans[present]]
        values[present] = design.data[spans[present]]
        submatrices = covariance[indices[:, :, None], indices[:, None, :]]
        result[start:end] = np.einsum("nij,ni,nj->n", submatrices, values, values)
    return result


def joint_contractions(
    design: csr_matrix,
    unit: IndexArray,
    score: FloatArray,
    derivatives: JointDerivatives,
    solve: Callable[[FloatArray], FloatArray],
) -> JointContractions:
    """Contract (C.5)/(C.6) using a supplied observed-Jacobian solve.

    Process unit scores in small batches. At most one batch of full-chart
    influences and its sparse design rows is live. The (C.7) inner covariance
    needs all identified coordinates, including retained effects.
    """
    n, dimension = design.shape
    if unit.shape != (n,) or score.shape != (n,):
        raise ValueError("joint BBP requires row-aligned sampling and scores")
    if derivatives.first.shape != (n,) or derivatives.second.shape != (n,):
        raise ValueError("the joint correction requires row-aligned derivatives")
    if np.any(unit < 0):
        raise ValueError("joint correction sampling codes must be nonnegative")
    units = int(unit.max(initial=-1)) + 1
    if units > n or units == 0:
        raise ValueError("joint correction sampling codes must enumerate the units")
    counts = np.bincount(unit, minlength=units)
    if np.any(counts == 0):
        raise ValueError("joint correction sampling codes must enumerate the units")
    stops = np.concatenate(([0], np.cumsum(counts)))
    order = np.argsort(unit, kind="stable")
    first_rows = np.empty(n, dtype=np.float64)
    covariance = np.zeros((dimension, dimension), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for start in range(0, units, _GROUPS_PER_SOLVE):
            end = min(start + _GROUPS_PER_SOLVE, units)
            rows = order[stops[start] : stops[end]]
            selected = design[rows]
            labels = unit[rows] - start
            local_rows = np.arange(rows.size)
            weight = csr_matrix(
                (score[rows], (labels, local_rows)),
                shape=(end - start, rows.size),
            )
            influences = solve((weight @ selected).toarray().T)
            covariance += influences @ influences.T
            entry_rows = np.repeat(local_rows, np.diff(selected.indptr))
            entries = selected.data * influences[selected.indices, labels[entry_rows]]
            index_derivative = np.bincount(
                entry_rows, weights=entries, minlength=rows.size
            )
            first_rows[rows] = derivatives.first[rows] * index_derivative
        first = design.T @ first_rows
        second = design.T @ (derivatives.second * _row_quadratic(design, covariance))
    if not all(np.isfinite(value).all() for value in (first, second, covariance)):
        raise FloatingPointError("the joint correction contractions are not finite")
    return JointContractions(first, second, covariance)


def joint_union_contractions(
    design: csr_matrix,
    pairs: GroupedCellPairs,
    score: FloatArray,
    derivatives: JointDerivatives,
    solve: Callable[[FloatArray], FloatArray],
) -> JointContractions:
    """Apply the ordered union once per coordinate to obtain both contractions."""
    n, d = design.shape
    columns = design.tocsc()
    values = np.zeros(n)
    first_rows = np.zeros(n) if np.any(derivatives.first) else None
    meat = np.empty((d, d))
    with np.errstate(over="raise", invalid="raise"):
        for start in range(0, d, _GROUPS_PER_SOLVE):
            stop = min(start + _GROUPS_PER_SOLVE, d)
            width = stop - start
            solved = None
            if first_rows is not None:
                directions = np.zeros((d, width))
                directions[np.arange(start, stop), np.arange(width)] = 1.0
                solved = solve(directions)
            for lane, column in enumerate(range(start, stop)):
                entries = slice(columns.indptr[column], columns.indptr[column + 1])
                rows = columns.indices[entries]
                values[rows] = score[rows] * columns.data[entries]
                paired = pairs.apply(values)
                values[rows] = 0.0
                meat[:, column] = design.T @ (score * paired)
                if first_rows is not None and solved is not None:
                    first_rows += paired * (design @ solved[:, lane])
        covariance = _exact_symmetric(solve(solve(_exact_symmetric(meat)).T).T)
        first = (
            np.zeros(d)
            if first_rows is None
            else design.T @ (derivatives.first * first_rows)
        )
        second = design.T @ (derivatives.second * _row_quadratic(design, covariance))
    if not all(np.isfinite(value).all() for value in (first, second, covariance)):
        raise FloatingPointError("the joint cell union contractions are not finite")
    return JointContractions(first, second, covariance)
