"""Exact response on independent parts of the ordinary log-index design."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.linalg import qr
from scipy.sparse.csgraph import connected_components

from powermean.model.log_exact import (
    _candidate_pivots,
    _integer_weights,
    _interpolate,
    _reduce_rational,
    _zero_rows,
    exact_log_origin,
)
from powermean.model.variance import FloatArray


@dataclass(frozen=True)
class ExactLogProjection:
    """Fixed pivot indices of the exact rows and their lift to coefficient space."""

    rows: bytes
    fixed_design: tuple[tuple[Fraction, ...], ...]
    lift: tuple[tuple[Fraction, ...], ...]
    targets: tuple[Fraction, ...]
    radius: tuple[Fraction, ...]

    def project(self, point: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
        """Fix the proved index coordinates and preserve the other pivot indices."""
        correction = tuple(
            value - sum(x * b for x, b in zip(row, point, strict=True))
            for row, value in zip(self.fixed_design, self.targets, strict=True)
        )
        return tuple(
            value + sum(x * d for x, d in zip(row, correction, strict=True))
            for row, value in zip(self.lift, point, strict=True)
        )


@dataclass(frozen=True, eq=False)
class ComponentChart:
    """The same design in separate coordinates and its exact lift to the solver."""

    design: FloatArray
    lift: tuple[tuple[Fraction, ...], ...]

    def displacement(self, step: FloatArray) -> tuple[Fraction, ...]:
        values = tuple(map(Fraction, step))
        return tuple(sum(x*v for x, v in zip(row, values, strict=True)) for row in self.lift)


def scaled_component(
    design: FloatArray, rows: np.ndarray, columns: np.ndarray,
) -> tuple[FloatArray, FloatArray]:
    """Normalize on the component so its small columns retain their curvature."""
    local = design[np.ix_(rows, columns)]
    # The incoming globally scaled columns have maxima below two. A local
    # column can only scale up, exactly, including from the subnormal range.
    exponent = np.frexp(np.max(np.abs(local), axis=0))[1] - 1
    with np.errstate(under="ignore"):
        return np.ldexp(local, -exponent), np.ldexp(1., exponent)


@dataclass(frozen=True)
class LogRowBasis:
    """Pivot rows and the uncoupled coordinates each active row uses."""

    pivots: tuple[int, ...]
    inverse: tuple[tuple[Fraction, ...], ...]
    components: tuple[int, ...]
    row_components: bytes

    @property
    def membership(self) -> np.ndarray:
        return np.frombuffer(self.row_components, dtype=np.intp)

    def parts(self, design: FloatArray) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Each component's pivot indices, original rows and independent columns."""
        pivots = np.asarray(self.pivots)
        labels, membership = np.asarray(self.components), self.membership
        for label in np.unique(labels):
            group = np.flatnonzero(labels == label)
            rows = np.flatnonzero(membership == label)
            pivot_rows = design[pivots[group]]
            scale = np.max(np.abs(pivot_rows), axis=0)
            scale[scale == 0.] = 1.
            with np.errstate(under="ignore"):
                _, order = qr(pivot_rows/scale, mode="r", pivoting=True, check_finite=False)
            # The floating QR orders the candidates. Only a proved independent
            # column can define a fitted-index coordinate or a zero target.
            rational = [list(map(Fraction, row)) for row in pivot_rows]
            columns = _reduce_rational(rational, order)
            assert len(columns) == len(group)
            yield group, rows, np.asarray(columns, dtype=np.intp)

    def newton_chart(
        self, original: FloatArray, scaled: FloatArray, scale: FloatArray,
    ) -> ComponentChart:
        """Re-express the same fitted index so independent score sums cannot mix."""
        design = np.zeros_like(scaled)
        for group, rows, columns in self.parts(original):
            local, _ = scaled_component(scaled, rows, columns)
            design[np.ix_(rows, group)] = local
        pivots = tuple(tuple(map(Fraction, row)) for row in design[list(self.pivots)].T)
        lift = tuple(tuple(
            Fraction(d)*sum(v*x for v, x in zip(row, column, strict=True))
            for column in pivots
        ) for row, d in zip(self.inverse, scale, strict=True))
        return ComponentChart(design, lift)


def _row_components(
    design: FloatArray, inverse: tuple[tuple[Fraction, ...], ...],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Use exact support in the pivot row basis to split the fitted index."""
    k = len(inverse)
    columns = tuple(_integer_weights(column) for column in zip(*inverse, strict=True))
    graph = np.eye(k, dtype=bool)
    member = np.empty(len(design), dtype=np.intp)
    block = max(1, 65536 // k)
    for start in range(0, len(design), block):
        section = slice(start, start + block)
        part = design[section]
        support = np.column_stack([~_zero_rows(part, weights) for weights in columns])
        # A row couples every pivot index it reads. A connected basis cannot
        # split again as more rows arrive.
        graph |= support.T @ support
        count, labels = connected_components(graph, directed=False)
        if count == 1:
            return None
        member[section] = np.where(support.any(axis=1), support.argmax(axis=1), -1)
    member = np.where(member >= 0, labels[member], -1).astype(np.intp, copy=False)
    return labels, member


def log_row_basis(design: FloatArray) -> LogRowBasis | None:
    """Prove separable row components in the original design.

    For independent pivot rows P, each design row is its exact contraction
    against P inverse followed by P. The graph on the contraction's nonzeros
    decomposes the criterion in the pivot indices.
    """
    k = design.shape[1]
    if not 1 < k <= len(design):
        return None
    for pivots in _candidate_pivots(design):
        inverse = _interpolate(design[pivots], np.eye(k))
        if inverse is not None:
            break
    else:
        return None
    components = _row_components(design, inverse)
    if components is None:
        return None
    labels, row_labels = components
    return LogRowBasis(tuple(pivots.tolist()), inverse, tuple(labels.tolist()), row_labels.tobytes())


def exact_log_projection(
    basis: LogRowBasis, design: FloatArray, outcome: FloatArray, offset: FloatArray,
    *, exposure: FloatArray | None = None,
) -> ExactLogProjection | None:
    """Prove exact responses in independent coordinates of the original design."""
    pivots = np.asarray(basis.pivots)
    exact = np.zeros(len(outcome), dtype=bool)
    indexes = []
    targets = []
    errors = []
    for group, rows, columns in basis.parts(design):
        pivot_design = design[np.ix_(pivots[group], columns)]
        origin = exact_log_origin(
            design[np.ix_(rows, columns)], outcome[rows], offset[rows],
            exposure=None if exposure is None else exposure[rows],
        )
        if origin is None:
            continue
        exact[rows] = True
        indexes.extend(group)
        for pivot in pivot_design:
            values = tuple(map(Fraction, pivot))
            targets.append(sum(x * b for x, b in zip(values, origin.reported, strict=True)))
            errors.append(sum(abs(x) * b for x, b in zip(values, origin.radius, strict=True)))
    if not indexes:
        return None
    lift = tuple(tuple(row[i] for i in indexes) for row in basis.inverse)
    radius = tuple(sum(abs(x) * b for x, b in zip(row, errors, strict=True)) for row in lift)
    fixed = tuple(tuple(map(Fraction, row)) for row in design[pivots[indexes]])
    return ExactLogProjection(exact.tobytes(), fixed, lift, tuple(targets), radius)
