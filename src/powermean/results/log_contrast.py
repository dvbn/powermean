"""Covariance of targets whose terms cancel in a rounded coefficient matrix."""

from __future__ import annotations

import warnings
from fractions import Fraction
from sys import float_info
from typing import TYPE_CHECKING

import numpy as np

from powermean.effects.targets import CovarianceProjection, ProjectedCovariance
from powermean.inference.hc import LEVERAGE_METHODS, adjusted_estimate, multipliers
from powermean.inference.leverage import dense_leverage
from powermean.inference.multiway import multiway_covariance, multiway_estimate
from powermean.inference.ssc import primitive_estimate
from powermean.inference.vcov import CovarianceWarning
from powermean.model.log_partial import scaled_component
from powermean.model.represented_point import RepresentedPoint
from powermean.model.variance import FloatArray
from powermean.results.covariance import cluster_codes, frequency_of
from powermean.systems.joint import JointEvaluation, _weighted_product

if TYPE_CHECKING:
    from powermean.results.retained import CovarianceRecord, RetainedFit


def _loss_of_precision(matrix: FloatArray, targets: FloatArray) -> bool:
    """A small signed contraction can be sensitive to forming the coefficient Gram."""
    selected = np.flatnonzero(np.any(targets, axis=0))
    v, t = matrix[np.ix_(selected, selected)], targets[:, selected]
    if not np.isfinite(v).all() or not np.isfinite(t).all():
        return False
    with np.errstate(all="ignore"):
        value = t @ v @ t.T
        scale = np.abs(t) @ np.abs(v) @ np.abs(t.T)
        if not np.isfinite(value).all() or not np.isfinite(scale).all():
            # The ratio is invariant under a common covariance scale
            # and under scaling each target by its own power of two.
            t = np.ldexp(t, -np.frexp(np.max(np.abs(t), axis=1))[1][:, None])
            v = np.ldexp(v, -np.frexp(np.max(np.abs(v)))[1])
            value = t @ v @ t.T
            scale = np.abs(t) @ np.abs(v) @ np.abs(t.T)
    return bool(np.any((scale > 0.) & (abs(value) <= np.sqrt(np.finfo(float).eps)*scale)))


def _target_meat(
    retained: RetainedFit, record: CovarianceRecord, values: FloatArray, active: np.ndarray,
    *, fisher: FloatArray | None = None,
) -> FloatArray:
    sample = retained.sample
    weights = sample.data.weight_values[active]
    frequency = frequency_of(sample)
    answer = record.answer
    if answer is not None and answer.multiway is not None:
        codes = tuple((column.name, column.codes[active]) for column in answer.request.clusters)
        form = answer.multiway.form
        estimate = multiway_estimate(values, codes, form=form)
        return multiway_covariance(
            estimate, answer.applied, form=form, dimensions=tuple(name for name, _ in codes),
        ).covariance
    cluster = None
    if record.cluster is not None:
        column = cluster_codes(sample, record.cluster)
        cluster = (column.name, column.codes[active])
    if record.method in LEVERAGE_METHODS:
        method, applied = record.method, record.applied
        assert method is not None and applied is not None
        if fisher is None:
            fisher = np.ones(len(weights))
        hat = dense_leverage(sample.design.matrix[active], weights, fisher, frequency=frequency)
        adjustment = multipliers(method, hat, applied.counts.count)
        estimate = adjusted_estimate(values, weights, adjustment.values, frequency=frequency)
    else:
        estimate = primitive_estimate(values, weights, frequency=frequency, cluster=cluster)
    assert isinstance(record.factor, float)
    with np.errstate(over="raise", invalid="raise"):
        return record.factor*estimate.covariance


def _target_rhs(
    loadings: tuple[tuple[Fraction, ...], ...], scale: FloatArray, live: np.ndarray,
) -> tuple[FloatArray, np.ndarray | None]:
    """Convert target loadings without overflowing before an inverse action."""
    exact = tuple(
        tuple(value / Fraction(d) for value, d in zip(target, scale, strict=True))
        for target, chosen in zip(loadings, live, strict=True) if chosen
    )
    try:
        return np.asarray(exact, dtype=float).T, None
    except OverflowError:
        # Leave one exponent of headroom for rounding. Scale only target
        # columns that need it, and restore their units after applying scores.
        edge = float_info.max_exp - 2
        shift = np.asarray([
            max(0, max(v.numerator.bit_length() - v.denominator.bit_length() for v in target) - edge)
            for target in exact
        ], dtype=np.intp)
        matrix = np.asarray([
            [value / (1 << int(power)) for value in target]
            for target, power in zip(exact, shift, strict=True)
        ], dtype=float).T
        return matrix, shift


def _component_influence(
    retained: RetainedFit, record: CovarianceRecord, targets: FloatArray, point: RepresentedPoint,
    evaluation: JointEvaluation,
) -> tuple[FloatArray, tuple[int, ...]]:
    """Contract each target against the proved component chart before forming its meat."""
    active, sample = evaluation.units.identifiers, retained.sample
    basis = point.basis
    assert basis is not None
    exact_rows = (
        None if point.projection is None else np.frombuffer(point.projection.rows, dtype=bool)
    )
    full = not evaluation.units.inactive.size
    design = sample.data.design if full else sample.data.design[active]
    scaled = sample.design.matrix if full else sample.design.matrix[active]
    curvature = evaluation.expected_curvature if record.bread == "expected" else evaluation.curvature
    pivots = np.asarray(basis.pivots)
    targets_exact = tuple(tuple(map(Fraction, target)) for target in targets)
    anchors = tuple(tuple(
        sum(x*b for x, b in zip(target, column, strict=True))
        for column in zip(*basis.inverse, strict=True)
    ) for target in targets_exact)
    factor = tuple(Fraction(sample.omega)*Fraction(scale) for scale in sample.design.scale)
    values = np.zeros((len(active), len(targets)))
    zero = np.ones(len(targets), dtype=bool)
    for group, rows, columns in basis.parts(design):
        if exact_rows is not None and exact_rows[rows].all():
            continue
        residual = evaluation.residual[rows]
        columns_of_pivots = design[np.ix_(pivots[group], columns)].T
        loadings = tuple(tuple(
            sum(Fraction(x)*target[i] for i, x in zip(group, column, strict=True)) / factor[j]
            for j, column in zip(columns, columns_of_pivots, strict=True)
        ) for target in anchors)
        loading_support = np.asarray(loadings, dtype=object) != 0
        live = loading_support.any(axis=1)
        zero &= ~live
        if not (live.any() and residual.any()):
            continue
        local, scale = scaled_component(scaled, rows, columns)
        rhs, shift = _target_rhs(loadings, scale, live)
        if np.any(loading_support[live].T & (rhs == 0.)):
            raise FloatingPointError("target loadings underflow in the row chart")
        weights = evaluation.weights[rows]
        bread = _weighted_product(local, weights, curvature[rows], "target bread")
        action = np.linalg.solve(bread.T, rhs)
        contributions = (weights*residual)[:, None] * (local @ action)
        if shift is not None:
            contributions = np.ldexp(contributions, shift)
        values[np.ix_(rows, live)] = contributions
    return values, tuple(np.flatnonzero(zero).tolist())


def projector(retained: RetainedFit, record: CovarianceRecord) -> CovarianceProjection | None:
    """Use the bound endpoint and the active request without revising either."""
    chart = retained.linear_chart
    normal = None if chart is None else chart.normal
    linear = retained.linear
    if record.answer is not None and record.answer.adjusted:
        return None
    precise = retained.represented_point
    basis = None if precise is None else precise.basis
    cert = retained.certificate
    evaluation = None if cert is None else cert.evaluation
    joint = evaluation if isinstance(evaluation, JointEvaluation) and basis is not None else None
    if joint is not None:
        active = joint.units.identifiers
    elif normal is not None and linear is not None:
        active = linear.units.identifiers
    else:
        return None

    def evaluate(targets: tuple[tuple[float, ...], ...]) -> ProjectedCovariance | None:
        request = np.asarray(targets, dtype=np.float64)
        if not _loss_of_precision(record.reported, request):
            return None
        try:
            with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise"):
                warnings.filterwarnings(
                    "ignore", message=r"^Covariance diagnostics:", category=CovarianceWarning,
                )
                if joint is None:
                    assert normal is not None
                    values, zero = normal.projected(request, active)
                else:
                    assert precise is not None
                    values, zero = _component_influence(retained, record, request, precise, joint)
                fisher = None if joint is None else joint.expected_curvature
                covariance = _target_meat(retained, record, values, active, fisher=fisher)
            return ProjectedCovariance(covariance, zero)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError):
            return None

    return evaluate
